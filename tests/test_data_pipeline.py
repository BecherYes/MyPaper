"""End-to-end smoke tests and zero-look-ahead-leakage unit tests for `wt-data` pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline.bge_m3_decouple import (
    decouple_kam_nonnegative_cone,
    fit_train_only_global_mean,
    load_e1_tensor_bundle,
    run_bge_m3_encode_and_decouple,
)
from src.data_pipeline.constants import CRID_TOPIC_COLS_6, FIN_FEATURE_COLS_28, GOV_FEATURE_COLS_10
from src.data_pipeline.io_utils import (
    ReadOnlyRawViolationError,
    TemporalLeakageError,
    TrainOnlyWinsorizerScaler,
    assert_output_not_in_raw,
)
from src.data_pipeline.mock_generator import generate_synthetic_raw_dataset
from src.data_pipeline.run_pipeline import run_full_tabular_and_text_pipeline


@pytest.fixture(scope="module")
def e2e_workspace(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Generate synthetic CSMAR/CNRDS raw tree and execute Steps 01-04 + BGE-M3 decoupling."""
    base_dir = tmp_path_factory.mktemp("mypaper_wt_data_smoke")
    raw_dir = base_dir / "raw"
    proc_dir = base_dir / "processed"
    emb_dir = base_dir / "embeddings"

    truth = generate_synthetic_raw_dataset(raw_dir, seed=42)
    pipeline_out = run_full_tabular_and_text_pipeline(
        raw_dir=raw_dir, out_dir=proc_dir, min_year=2017, max_year=2024
    )
    decouple_out = run_bge_m3_encode_and_decouple(
        processed_dir=proc_dir,
        embeddings_dir=emb_dir,
        use_mock_encoder=True,
        checkpoint_every_firms=4,  # 12 firms -> 3 atomic checkpoints
    )
    return {
        "raw_dir": raw_dir,
        "proc_dir": proc_dir,
        "emb_dir": emb_dir,
        "truth": truth,
        "pipeline_out": pipeline_out,
        "decouple_out": decouple_out,
    }


def test_readonly_raw_guard_blocks_writes_inside_raw(tmp_path: Path) -> None:
    """Verify `assert_output_not_in_raw` physically blocks writing anywhere inside `raw_dir`."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    with pytest.raises(ReadOnlyRawViolationError):
        assert_output_not_in_raw(raw_dir / "sub", raw_dir)
    with pytest.raises(ReadOnlyRawViolationError):
        assert_output_not_in_raw(raw_dir, raw_dir)


def test_step01_as_first_reported_and_train_only_scaler(e2e_workspace: dict) -> None:
    """Verify As-First-Reported filtering, rollback restoration, 28 ratios, |DA|, and Train-Only scaler."""
    fin_df: pd.DataFrame = e2e_workspace["pipeline_out"]["financials"]
    proc_dir: Path = e2e_workspace["proc_dir"]

    # 12 non-financial firms (J66 `601398` dropped!) x 8 years (2017..2024) = 96 firm-years
    assert "601398" not in set(fin_df["Stkcd"])
    assert "000001" in set(fin_df["Stkcd"])  # Leading zeros restored from `"1"`!
    assert len(fin_df) == 12 * 8

    # Verify `000001` in 2020 rejected `2020-01-01` (TA=9.99e11), `Typrep='B'`, and post-cutoff `IfCorrect=1`
    row_01_2020 = fin_df[(fin_df["Stkcd"] == "000001") & (fin_df["Year"] == 2020)].iloc[0]
    # Inflated first-reported revenue (1.88e9) gives much higher asset_turnover than post-restatement (9.0e8)
    assert row_01_2020["asset_turnover"] > 0.75

    # Verify `FR_Restate_Compare` BeforeAmount physical rollback executed on `000002` in 2021
    meta_01 = json.loads((proc_dir / "01_financials_meta.json").read_text(encoding="utf-8"))
    assert meta_01["restate_compare_restored_cells"] == 1
    assert meta_01["balance_sheet_filter"]["dropped_non_dec31_or_jan01"] >= 1
    assert meta_01["balance_sheet_filter"]["dropped_ifcorrect_1"] >= 1
    assert meta_01["fin_scaler"]["fitted_years"] == [2018, 2019, 2020, 2021]

    # All 28 scaled financial features exist and have zero NaNs
    scaled_cols = [f"{c}_scaled" for c in FIN_FEATURE_COLS_28]
    assert len(scaled_cols) == 28
    assert not fin_df[scaled_cols].isna().any().any()
    assert fin_df["Abs_DA"].notna().all()

    # Passing Val/Test rows into `TrainOnlyWinsorizerScaler.fit()` MUST raise TemporalLeakageError!
    bad_scaler = TrainOnlyWinsorizerScaler()
    with pytest.raises(TemporalLeakageError):
        bad_scaler.fit(fin_df, feature_cols=FIN_FEATURE_COLS_28, partition_col="partition", year_col="Year")


def test_step02_card_cpa_disambiguation_rotation_and_lagged_inquiry_firewall(e2e_workspace: dict) -> None:
    """Verify CARD CPA disambiguation, 5-year mandatory rotation DID, and zero year-t inquiry leakage."""
    gov_df: pd.DataFrame = e2e_workspace["pipeline_out"]["governance"]

    # 1. Common-name disambiguation: `"张伟"` at 立信 (`000001` in 2019) vs `"张伟"` at 天健 (`600005` in 2019)
    uid_lixin = gov_df.loc[(gov_df["Stkcd"] == "000001") & (gov_df["Year"] == 2019), "Signer1_UID"].iloc[0]
    uid_tianjian = gov_df.loc[(gov_df["Stkcd"] == "600005") & (gov_df["Year"] == 2019), "Signer1_UID"].iloc[0]
    assert uid_lixin == "CARD:CPA_001"
    assert uid_tianjian == "CARD:CPA_999"
    assert uid_lixin != uid_tianjian

    # 2. Statutory 5-year mandatory CPA rotation on `000001` in 2020 (signed 2015..2019, firm_switch == 0)
    g01 = gov_df[gov_df["Stkcd"] == "000001"].set_index("Year")
    assert int(g01.loc[2019, "cpa_tenure"]) == 5
    assert int(g01.loc[2020, "firm_switch"]) == 0
    assert int(g01.loc[2020, "MandatoryRot_Event"]) == 1
    assert int(g01.loc[2019, "MandatoryRot_Post"]) == 0
    assert int(g01.loc[2020, "MandatoryRot_Post"]) == 1
    assert int(g01.loc[2020, "EventTime_Rot"]) == 0
    assert int(g01.loc[2022, "EventTime_Rot"]) == 2

    # 3. Hard Firewall on CRID inquiries in View 3 (`x_gov`):
    #    `000003` received a 2022 inquiry letter on `2023-06-18` (> 2023-05-01 screening date of 2022 report):
    #    MUST NOT appear in 2022 `inq_lag12_flag`, and MUST appear in 2023 `inq_lag12_flag` (as t-1 lag)!
    g03 = gov_df[gov_df["Stkcd"] == "000003"].set_index("Year")
    assert int(g03.loc[2022, "inq_lag12_flag"]) == 0
    assert int(g03.loc[2023, "inq_lag12_flag"]) == 1

    #    `002009` received a 2023 inquiry letter on `2024-06-25`: MUST be 0 in 2023 `inq_lag12_flag`!
    g09 = gov_df[gov_df["Stkcd"] == "002009"].set_index("Year")
    assert int(g09.loc[2023, "inq_lag12_flag"]) == 0

    scaled_gov = [f"{c}_scaled" for c in GOV_FEATURE_COLS_10]
    assert len(scaled_gov) == 10
    assert not gov_df[scaled_gov].isna().any().any()


def test_step03_may1_point_in_time_label_masking_and_clean_opinion_failure(e2e_workspace: dict) -> None:
    """Verify May 1 Point-in-Time label masking across Train/Val/Test and C1-1 clean-opinion DVs."""
    lbl_df: pd.DataFrame = e2e_workspace["pipeline_out"]["labels"]
    idx_df = lbl_df.set_index(["Stkcd", "Year"])

    # 1. `000001` 2020 restated on `2022-06-15 <= 2023-04-30`: visible in Y_train_tuning & C1-1 Fail_Restate
    assert int(idx_df.loc[("000001", 2020), "Y_train_tuning"]) == 1
    assert int(idx_df.loc[("000001", 2020), "Fail_Restate"]) == 1

    # 2. `000002` 2021 restated on `2023-11-20` (> 2023-04-30 tuning mask, <= 2024-04-30 refit mask):
    assert int(idx_df.loc[("000002", 2021), "Y_train_tuning"]) == 0
    assert int(idx_df.loc[("000002", 2021), "Y_train_refit_2024"]) == 1

    # 3. Val (2022) cutoff `2024-04-30` (< 2024-05-01 Test screening):
    #    `600005` (announced `2024-08-10`) MUST be masked to 0; `000003` (announced `2024-04-10`) is 1!
    assert int(idx_df.loc[("600005", 2022), "Y_val"]) == 0
    assert int(idx_df.loc[("000003", 2022), "Y_val"]) == 1

    # 4. Multi-year financial fraud `"2022;2023"` on `002009` announced `2025-05-20`:
    #    Masked to 0 on 2022 Val, visible 1 on 2023 Test!
    assert int(idx_df.loc[("002009", 2022), "Y_val"]) == 0
    assert int(idx_df.loc[("002009", 2023), "Y_test"]) == 1

    # 5. Non-error policy change (`002010` 2020) & non-financial short-swing trade (`600008` 2020) -> 0!
    assert int(idx_df.loc[("002010", 2020), "Ever_Misstate"]) == 0
    assert int(idx_df.loc[("600008", 2020), "Ever_Misstate"]) == 0

    # 6. Disclaimer of opinion (`600007` 2023, `CleanOpinion == 0`) excluded (`NaN`) from C1-1 clean-opinion DV
    assert np.isnan(idx_df.loc[("600007", 2023), "AuditFail"])


def test_step04_text_segmentation_csa1504_and_crid_train_firewall(e2e_workspace: dict) -> None:
    """Verify MD&A regex segmentation, KAM 12-topic normalization, CSA 1504 L_k=0, and CRID firewall."""
    txt_out: dict = e2e_workspace["pipeline_out"]["text"]
    mda_segs: pd.DataFrame = txt_out["mda_segments"]
    kam_items: pd.DataFrame = txt_out["kam_items"]
    txt_sum: pd.DataFrame = txt_out["text_summary"]
    crid_aux: pd.DataFrame = txt_out["crid_aux"]

    # Risk weights per firm-year sum to 1.0
    w_sums = mda_segs.groupby(["Stkcd", "Year"])["risk_weight"].sum()
    assert np.allclose(w_sums.to_numpy(), 1.0, atol=1e-6)

    # CSA 1504 Article 6: `600007` in 2023 (`无法表示意见`) MUST have `KAM_Num == 0`
    kam_600007_2023 = txt_sum.loc[(txt_sum["Stkcd"] == "600007") & (txt_sum["Year"] == 2023), "KAM_Num"].iloc[0]
    assert int(kam_600007_2023) == 0
    assert kam_items[(kam_items["Stkcd"] == "600007") & (kam_items["Year"] == 2023)].empty

    # Topic IDs strictly within {1..12}
    assert set(kam_items["topic_id"].unique()).issubset(set(range(1, 13)))

    # CRID Train-Only Firewall: `000001` in 2019 (Train) has positive inquiry topics,
    # whereas ALL Val & Test rows (including `000003` 2022 & `002009` 2023) are strictly 0!
    r_train_hit = crid_aux[(crid_aux["Stkcd"] == "000001") & (crid_aux["Year"] == 2019)].iloc[0]
    assert int(r_train_hit["aux_mask"]) == 1
    assert int(r_train_hit[CRID_TOPIC_COLS_6].sum()) >= 2

    non_train_aux = crid_aux[crid_aux["partition"] != "train"]
    assert (non_train_aux["aux_mask"] == 0).all()
    assert int(non_train_aux[CRID_TOPIC_COLS_6].to_numpy().sum()) == 0


def test_bge_m3_checkpoint_resume_energy_conservation_and_dual_exports(e2e_workspace: dict) -> None:
    """Verify checkpoint resume, EB shrinkage sparse-cell safety, energy conservation, `.pt` & `.dta`."""
    proc_dir: Path = e2e_workspace["proc_dir"]
    emb_dir: Path = e2e_workspace["emb_dir"]
    decouple_out: dict = e2e_workspace["decouple_out"]

    # 1. Verify initial run computed 3 chunks (12 firms / 4 firms per chunk), and rerun resumes all 3!
    assert decouple_out["checkpoint_stats"]["computed_chunks"] == 3
    rerun = run_bge_m3_encode_and_decouple(
        processed_dir=proc_dir,
        embeddings_dir=emb_dir,
        use_mock_encoder=True,
        checkpoint_every_firms=4,
    )
    assert rerun["checkpoint_stats"]["resumed_chunks"] == 3
    assert rerun["checkpoint_stats"]["computed_chunks"] == 0

    # 2. Verify `mu_train` rejects look-ahead years >= 2022
    fake_mda = pd.DataFrame({"Year": [2022], "partition": ["train"]})
    with pytest.raises(TemporalLeakageError):
        fit_train_only_global_mean(
            fake_mda, np.ones((1, 16), dtype=np.float32),
            pd.DataFrame(columns=["Year", "partition"]), np.zeros((0, 16), dtype=np.float32),
        )

    # 3. Verify Empirical Bayes shrinkage & 2nd-order Gram-Schmidt orthogonality even on 100% sparse unseen cells
    rng = np.random.default_rng(123)
    raw_vecs = rng.normal(size=(5, 32)).astype(np.float32)
    unit_vecs = raw_vecs / np.linalg.norm(raw_vecs, axis=1, keepdims=True)
    sparse_kam_df = pd.DataFrame([
        {"Stkcd": "000001", "Year": 2017, "AuditFirmNorm": "立信", "CSRC_Ind": "C39", "topic_id": 1},
        {"Stkcd": "000002", "Year": 2017, "AuditFirmNorm": "立信", "CSRC_Ind": "C27", "topic_id": 2},
        # Unseen firm, unseen industry, unseen topic in 2018 -> tests n_{a,c,tau}=0, n_{a,tau}=0, n_{c,tau}=0!
        {"Stkcd": "999999", "Year": 2018, "AuditFirmNorm": "全新所", "CSRC_Ind": "S90", "topic_id": 11},
        # Same firm & topic as 2017 -> tests positive self-copy + orthogonal peer decomposition!
        {"Stkcd": "000001", "Year": 2018, "AuditFirmNorm": "立信", "CSRC_Ind": "C39", "topic_id": 1},
        {"Stkcd": "000002", "Year": 2018, "AuditFirmNorm": "立信", "CSRC_Ind": "C27", "topic_id": 1},
    ])
    # Force row 3 (`000001` 2018) to have positive overlap with row 0 (`000001` 2017)
    unit_vecs[3] = (0.7 * unit_vecs[0] + 0.3 * unit_vecs[1])
    unit_vecs[3] /= np.linalg.norm(unit_vecs[3])

    dec = decouple_kam_nonnegative_cone(sparse_kam_df, unit_vecs, peer_mode="lagged_t_minus_1")
    assert not np.isnan(dec["e_spec"]).any()
    energy_tot = dec["rho_self"] + dec["rho_peer"] + np.sum(dec["e_spec"] ** 2, axis=1)
    assert np.allclose(energy_tot, 1.0, atol=1e-5)
    # Pairwise orthogonality check on row 3 (`c1 > 0`): `e_self _|_ e_peer` and `e_self _|_ e_spec`
    assert abs(float(np.dot(dec["e_self"][3], dec["e_peer"][3]))) < 1e-5
    assert abs(float(np.dot(dec["e_self"][3], dec["e_spec"][3]))) < 1e-5

    # 4. Verify Track E (`E1`) `.pt` bundle shapes & Disclaimer Null-Sink compatibility (`L_k == 0`)
    bundle = load_e1_tensor_bundle(decouple_out["pt_path"])
    assert np.asarray(bundle["e_mda"]).shape == (96, 32, 1024)
    assert np.asarray(bundle["e_kam_spec"]).shape == (96, 6, 1024)
    assert np.asarray(bundle["x_fin"]).shape == (96, 28)
    assert np.asarray(bundle["x_gov"]).shape == (96, 10)
    # Disclaimer row (`600007`, 2023) has `kam_lengths == 0`
    obs_pairs = list(zip(bundle["stkcd"], np.asarray(bundle["year"]).tolist()))
    disc_idx = obs_pairs.index(("600007", 2023))
    assert int(np.asarray(bundle["kam_lengths"])[disc_idx]) == 0

    # 5. Verify Track C (`C1-1`) Stata `.dta` & `.parquet` exports + Supply-Side Dual IVs
    stata_df = pd.read_stata(decouple_out["c1_dta_path"])
    assert len(stata_df) == 96
    # Disclaimer row has NaN Div_MK, all other 95 rows have valid Div_MK
    assert int(stata_df["Div_MK"].notna().sum()) == 95
    # Supply-side Dual IVs populated and non-null on cross-major-industry shared-CPA / shared-ProvFirm clients
    r01_2019 = stata_df[(stata_df["Stkcd"] == "000001") & (stata_df["Year"] == 2019)].iloc[0]
    assert pd.notna(r01_2019["IV1_CPAPeerDiv"])       # From `000003` (I65 != C39, shares CPA_001)
    assert pd.notna(r01_2019["IV2_ProvFirmPeerDiv"])  # From `000004` (F51 != C39, 立信+广东, diff CPA_004)


def test_colab_notebook_json_and_cli_entry(tmp_path: Path, e2e_workspace: dict) -> None:
    """Verify `01_bge_m3_encode_decouple.ipynb` is standalone lightweight T4 nbformat v4 and CLI supports both modes."""
    repo_root = Path(__file__).resolve().parents[1]
    nb_path = repo_root / "notebooks" / "colab" / "01_bge_m3_encode_decouple.ipynb"
    cli_path = repo_root / "notebooks" / "colab" / "01_bge_m3_encode_decouple.py"

    nb_text = nb_path.read_text(encoding="utf-8")
    nb_json = json.loads(nb_text)
    assert nb_json["nbformat"] == 4
    assert nb_json["metadata"]["colab"]["gpuType"] == "T4"
    assert len(nb_json["cells"]) >= 4
    # Standalone Notebook must not require cloning the repo or importing src.data_pipeline
    assert "src.data_pipeline" not in nb_text

    # 1. On-the-fly CLI mode (`--mock-encoder`)
    cli_emb_out = tmp_path / "cli_emb_test"
    cmd = [
        sys.executable,
        str(cli_path),
        "--processed-dir",
        str(e2e_workspace["proc_dir"]),
        "--embeddings-dir",
        str(cli_emb_out),
        "--checkpoint-every-firms",
        "6",
        "--mock-encoder",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "[BGE-M3 Encode & Orthogonal Decouple Complete]" in proc.stdout
    assert (cli_emb_out / "shared_bge_m3_2017_2024.pt").exists()
    assert (cli_emb_out / "panel_c1_div_mk.dta").exists()

    # 2. Decoupled precomputed raw FP16 `.npy` mode (`--precomputed-raw-dir`)
    raw_dir = tmp_path / "precomputed_raw"
    raw_dir.mkdir()
    mda_df = pd.read_parquet(e2e_workspace["proc_dir"] / "04_mda_segments.parquet")
    kam_df = pd.read_parquet(e2e_workspace["proc_dir"] / "04_kam_items.parquet")
    rng = np.random.default_rng(7)
    raw_mda = rng.normal(size=(len(mda_df), 1024)).astype(np.float32)
    raw_mda /= np.linalg.norm(raw_mda, axis=1, keepdims=True)
    raw_kam = rng.normal(size=(len(kam_df), 1024)).astype(np.float32)
    raw_kam /= np.linalg.norm(raw_kam, axis=1, keepdims=True)
    np.save(raw_dir / "raw_mda_embs.npy", raw_mda.astype(np.float16))
    np.save(raw_dir / "raw_kam_embs.npy", raw_kam.astype(np.float16))

    precomp_out = tmp_path / "precomp_emb_out"
    cmd_pre = [
        sys.executable,
        str(cli_path),
        "--processed-dir",
        str(e2e_workspace["proc_dir"]),
        "--embeddings-dir",
        str(precomp_out),
        "--precomputed-raw-dir",
        str(raw_dir),
    ]
    proc_pre = subprocess.run(cmd_pre, capture_output=True, text=True, check=True)
    assert "precomputed_raw_npy" in proc_pre.stdout
    assert (precomp_out / "shared_bge_m3_2017_2024.pt").exists()
    assert (precomp_out / "panel_c1_div_mk.dta").exists()
