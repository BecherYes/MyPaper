"""Deep diagnostic on panel_c1_div_mk.parquet and 02_audit_governance_panel.parquet."""
from pathlib import Path
import pandas as pd
import numpy as np

df = pd.read_parquet("data/embeddings/panel_c1_div_mk.parquet")
gov = pd.read_parquet("data/processed/02_audit_governance_panel.parquet")

print("=== 1. Sample Filter Diagnostics ===")
print("Total rows:", len(df))
print("CSRC_Major value counts:", df["CSRC_Major"].value_counts().to_dict())
print("IsST == 1:", int((df["IsST"] == 1).sum()))
print("KAM_Num == 0:", int((df["KAM_Num"] == 0).sum()))
print("Div_MK isna:", int(df["Div_MK"].isna().sum()))
print("Div_MK isna & KAM_Num >= 1:", int((df["Div_MK"].isna() & (df["KAM_Num"] >= 1)).sum()))
print("Div_MK notna & KAM_Num == 0:", int((df["Div_MK"].notna() & (df["KAM_Num"] == 0)).sum()))
print("opinion_code value counts:", df["opinion_code"].value_counts().to_dict())
print("CleanOpinion value counts:", df["CleanOpinion"].value_counts().to_dict())
print("IC_Weakness value counts:", df["IC_Weakness"].value_counts().to_dict())

mask_base = (df["CSRC_Major"] != "J") & (df["IsST"] == 0) & (df["KAM_Num"] >= 1) & (df["Div_MK"].notna())
mask_clean = mask_base & (df["CleanOpinion"] == 1)
print(f"Non-Fin, Non-ST, KAM>=1, Div_MK notna: {mask_base.sum()} rows, {df.loc[mask_base, 'Stkcd'].nunique()} firms")
print(f"  + CleanOpinion==1: {mask_clean.sum()} rows, {df.loc[mask_clean, 'Stkcd'].nunique()} firms")

print("\n=== 2. AuditFail / Fail_Restate / Fail_Viol by Year (Clean Sample) ===")
sub = df.loc[mask_clean]
print(sub.groupby("Year")[["Fail_Restate", "Fail_Viol", "AuditFail", "Abs_DA", "Div_MK", "Inq_Curr_Flag"]].agg(["count", "mean"]).to_string())

print("\n=== 3. Check IV1_CPAPeerDiv & IV2_ProvFirmPeerDiv vs Div_MK ===")
print("Correlations in panel_c1_div_mk:")
cols_iv = ["Div_MK", "RawDiv", "Div_MK_lagpeer", "IV1_CPAPeerDiv", "IV2_ProvFirmPeerDiv", "Rho_Self_Mean", "Rho_Peer_Mean", "Spec_Energy_Mean"]
print(sub[cols_iv].corr().round(4).to_string())

print("\nCompare panel_c1 IV columns with 02_audit_governance_panel IV columns:")
for col in ["IV1_CPAPeerDiv", "IV2_ProvFirmPeerDiv", "Spillover_PeerInq_Lag1"]:
    print(f"  02_gov[{col}] non-null={gov[col].notna().sum()}, mean={gov[col].mean() if gov[col].notna().any() else 'NaN'}, std={gov[col].std() if gov[col].notna().any() else 'NaN'}")
    print(f"  c1    [{col}] non-null={df[col].notna().sum()}, mean={df[col].mean() if df[col].notna().any() else 'NaN'}, std={df[col].std() if df[col].notna().any() else 'NaN'}")

print("\n=== 4. Inspect Signer UIDs and Spillover_PeerInq_Lag1 reconstruction feasibility ===")
m = df[["Stkcd", "Year", "CSRC_Major", "CSRC_Ind", "Province", "AuditFirmNorm", "Div_MK", "RawDiv", "Inq_Curr_Flag"]].merge(
    gov[["Stkcd", "Year", "Signer1_UID", "Signer2_UID", "Signers_Pipe", "inq_lag1_flag", "inq_lag2_flag", "cpa_tenure", "firm_switch"]],
    on=["Stkcd", "Year"], how="left"
)
print("Signer1_UID non-null:", m["Signer1_UID"].notna().sum(), "nunique:", m["Signer1_UID"].nunique())
print("Signer2_UID non-null:", m["Signer2_UID"].notna().sum(), "nunique:", m["Signer2_UID"].nunique())
print("Sample Signer1_UID:", m["Signer1_UID"].dropna().head(5).tolist())
print("Sample Signer2_UID:", m["Signer2_UID"].dropna().head(5).tolist())
print("inq_lag1_flag mean:", m["inq_lag1_flag"].mean(), "sum:", m["inq_lag1_flag"].sum())
print("Inq_Curr_Flag mean:", m["Inq_Curr_Flag"].mean(), "sum:", m["Inq_Curr_Flag"].sum())

# Test reconstructing CPA Peer Div and ProvFirm Peer Div and Spillover_PeerInq_Lag1
# Stack signers
s1 = m[["Stkcd", "Year", "CSRC_Major", "Div_MK", "Inq_Curr_Flag", "Signer1_UID"]].rename(columns={"Signer1_UID": "CPA_UID"}).dropna(subset=["CPA_UID"])
s2 = m[["Stkcd", "Year", "CSRC_Major", "Div_MK", "Inq_Curr_Flag", "Signer2_UID"]].rename(columns={"Signer2_UID": "CPA_UID"}).dropna(subset=["CPA_UID"])
s_all = pd.concat([s1, s2], ignore_index=True).drop_duplicates(subset=["Stkcd", "Year", "CPA_UID"])
print(f"Total firm-year-CPA links: {len(s_all)}")
cpa_yr_cnt = s_all.groupby(["CPA_UID", "Year"])["Stkcd"].nunique()
print("CPA clients per year dist:", cpa_yr_cnt.value_counts().sort_index().head(10).to_dict())

# Check how many rows have >=1 other non-same-CSRC_Major client for same CPA in Year t (for IV1) and Year t-1 (for Spillover)
# For Year t-1 inquiry spillover:
s_prev = s_all[["CPA_UID", "Year", "Stkcd", "CSRC_Major", "Inq_Curr_Flag"]].copy()
s_prev["Year"] = s_prev["Year"] + 1  # shift to t
s_prev = s_prev.rename(columns={"Stkcd": "Peer_Stkcd", "CSRC_Major": "Peer_Major", "Inq_Curr_Flag": "Peer_Inq_Lag1"})
joined_spill = s_all[["Stkcd", "Year", "CSRC_Major", "CPA_UID"]].merge(s_prev, on=["CPA_UID", "Year"], how="inner")
joined_spill = joined_spill[(joined_spill["Stkcd"] != joined_spill["Peer_Stkcd"]) & (joined_spill["CSRC_Major"] != joined_spill["Peer_Major"])]
spill_agg = joined_spill.groupby(["Stkcd", "Year"])["Peer_Inq_Lag1"].max().reset_index()
print(f"Reconstructed Spillover_PeerInq_Lag1: matched firm-years={len(spill_agg)}, positive(==1)={int((spill_agg['Peer_Inq_Lag1']>0).sum())}")

# For IV1 (same CPA, same Year, different CSRC_Major)
s_cur = s_all[["CPA_UID", "Year", "Stkcd", "CSRC_Major", "Div_MK"]].dropna(subset=["Div_MK"])
j_iv1 = s_cur.merge(s_cur, on=["CPA_UID", "Year"], suffixes=("", "_p"))
j_iv1 = j_iv1[(j_iv1["Stkcd"] != j_iv1["Stkcd_p"]) & (j_iv1["CSRC_Major"] != j_iv1["CSRC_Major_p"])]
iv1_rec = j_iv1.groupby(["Stkcd", "Year"])["Div_MK_p"].mean().reset_index(name="IV1_recomp")
chk1 = df[["Stkcd", "Year", "Div_MK", "IV1_CPAPeerDiv", "IV2_ProvFirmPeerDiv"]].merge(iv1_rec, on=["Stkcd", "Year"], how="left")
print(f"Recomputed IV1_CPA_NonSameMajor: non-null={chk1['IV1_recomp'].notna().sum()}, mean={chk1['IV1_recomp'].mean():.4f}, std={chk1['IV1_recomp'].std():.4f}")
print("Corr(IV1_recomp, IV1_CPAPeerDiv):", chk1["IV1_recomp"].corr(chk1["IV1_CPAPeerDiv"]))
print("Corr(IV1_recomp, IV2_ProvFirmPeerDiv):", chk1["IV1_recomp"].corr(chk1["IV2_ProvFirmPeerDiv"]))
print("Corr(IV1_recomp, Div_MK):", chk1["IV1_recomp"].corr(chk1["Div_MK"]))

# For IV2 (same AuditFirmNorm, same Province, same Year, different CSRC_Major)
pf = df[["Stkcd", "Year", "AuditFirmNorm", "Province", "CSRC_Major", "Div_MK"]].dropna(subset=["AuditFirmNorm", "Province", "Div_MK"])
grp_tot = pf.groupby(["AuditFirmNorm", "Province", "Year"])["Div_MK"].agg(["sum", "count"]).reset_index()
grp_maj = pf.groupby(["AuditFirmNorm", "Province", "Year", "CSRC_Major"])["Div_MK"].agg(["sum", "count"]).reset_index()
pf2 = pf.merge(grp_tot, on=["AuditFirmNorm", "Province", "Year"], suffixes=("", "_tot")).merge(
    grp_maj, on=["AuditFirmNorm", "Province", "Year", "CSRC_Major"], suffixes=("_tot", "_maj")
)
pf2["n_other"] = pf2["count_tot"] - pf2["count_maj"]
pf2["IV2_recomp"] = np.where(pf2["n_other"] > 0, (pf2["sum_tot"] - pf2["sum_maj"]) / pf2["n_other"], np.nan)
chk2 = chk1.merge(pf2[["Stkcd", "Year", "IV2_recomp"]], on=["Stkcd", "Year"], how="left")
print(f"Recomputed IV2_ProvFirm_NonSameMajor: non-null={chk2['IV2_recomp'].notna().sum()}, mean={chk2['IV2_recomp'].mean():.4f}, std={chk2['IV2_recomp'].std():.4f}")
print("Corr(IV2_recomp, IV1_CPAPeerDiv):", chk2["IV2_recomp"].corr(chk2["IV1_CPAPeerDiv"]))
print("Corr(IV2_recomp, IV2_ProvFirmPeerDiv):", chk2["IV2_recomp"].corr(chk2["IV2_ProvFirmPeerDiv"]))
print("Corr(IV2_recomp, Div_MK):", chk2["IV2_recomp"].corr(chk2["Div_MK"]))

print("\n=== 5. Check MandatoryRot_Event / MandatoryRot_Post / EventTime_Rot ===")
print("MandatoryRot_Event by Year:", df.groupby("Year")["MandatoryRot_Event"].sum().to_dict())
print("MandatoryRot_Post by Year:", df.groupby("Year")["MandatoryRot_Post"].sum().to_dict())
print("EventTime_Rot value counts:", df["EventTime_Rot"].value_counts().sort_index().to_dict())
print("MandatoryRot_Event & Switch==0:", int(((df["MandatoryRot_Event"] == 1) & (df["Switch"] == 0)).sum()))
print("MandatoryRot_Event & Switch==1:", int(((df["MandatoryRot_Event"] == 1) & (df["Switch"] == 1)).sum()))
