"""Data loader & strict zero-leakage contract checker for `shared_bge_m3_2017_2024.pt`."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment,misc]
    _HAS_TORCH = False


def load_shared_bundle(path: str | Path) -> Dict[str, Any]:
    """Load `shared_bge_m3_2017_2024.pt` saved by either PyTorch or pickle fallback."""
    bundle_path = Path(path)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Shared embedding bundle not found: {bundle_path}")

    with open(bundle_path, "rb") as f:
        header = f.read(4)

    # PyTorch zip format starts with PK\x03\x04; Python pickle starts with 0x80
    if header.startswith(b"PK") and _HAS_TORCH:
        data = torch.load(bundle_path, map_location="cpu", weights_only=False)
    else:
        with open(bundle_path, "rb") as f:
            data = pickle.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Expected dict bundle in {bundle_path}, got {type(data)}")
    return data


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if _HAS_TORCH and torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def verify_data_contract(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Validate shapes, dtypes, Out-of-Time split masks, and zero future leakage."""
    required_keys = [
        "stkcd",
        "year",
        "partition",
        "clean_opinion",
        "is_first_time_offender",
        "e_mda",
        "mda_mask",
        "mda_lengths",
        "e_kam_spec",
        "kam_mask",
        "kam_lengths",
        "rho_self",
        "rho_peer",
        "rho_self_mean",
        "rho_peer_mean",
        "x_fin",
        "x_gov",
        "y_train_tuning",
        "y_train_refit_2024",
        "y_val",
        "y_test",
        "y_active",
        "y_inq_aux",
        "inq_aux_mask",
        "mu_train",
    ]
    missing = [k for k in required_keys if k not in bundle]
    if missing:
        raise ValueError(f"Missing required keys in bundle: {missing}")

    n = len(bundle["year"])
    e_mda = _to_numpy(bundle["e_mda"])
    e_kam = _to_numpy(bundle["e_kam_spec"])
    x_fin = _to_numpy(bundle["x_fin"])
    x_gov = _to_numpy(bundle["x_gov"])
    y_inq = _to_numpy(bundle["y_inq_aux"])
    inq_mask = _to_numpy(bundle["inq_aux_mask"]).astype(bool)
    part = np.asarray(bundle["partition"])
    years = _to_numpy(bundle["year"]).astype(np.int64)

    assert e_mda.shape == (n, 32, 1024), f"Unexpected e_mda shape: {e_mda.shape}"
    assert e_kam.shape == (n, 6, 1024), f"Unexpected e_kam_spec shape: {e_kam.shape}"
    assert x_fin.shape == (n, 28), f"Unexpected x_fin shape: {x_fin.shape}"
    assert x_gov.shape == (n, 10), f"Unexpected x_gov shape: {x_gov.shape}"
    assert y_inq.shape == (n, 6), f"Unexpected y_inq_aux shape: {y_inq.shape}"

    # Zero-leakage check 1: Out-of-Time year disjointness
    prior_years = sorted(set(years[part == "prior_base"].tolist()))
    train_years = sorted(set(years[part == "train"].tolist()))
    val_years = sorted(set(years[part == "val"].tolist()))
    test_years = sorted(set(years[part == "test"].tolist()))
    if train_years and val_years and max(train_years) >= min(val_years):
        raise AssertionError(f"Temporal overlap train={train_years} vs val={val_years}")
    if val_years and test_years and max(val_years) >= min(test_years):
        raise AssertionError(f"Temporal overlap val={val_years} vs test={test_years}")

    # Zero-leakage check 2: CRID aux head strictly train-only
    non_train = part != "train"
    if bool(inq_mask[non_train].any()) or float(np.abs(y_inq[non_train]).sum()) > 0.0:
        raise AssertionError("Leakage detected: non-train rows have active CRID aux labels!")

    # Zero-leakage check 3: mu_train fitted strictly on train years
    mu_meta = bundle.get("mu_train_meta", {})
    fitted_years = [int(y) for y in mu_meta.get("fitted_years", [])]
    if fitted_years and any(y not in train_years for y in fitted_years):
        raise AssertionError(f"mu_train fitted outside train years: {fitted_years}")

    return {
        "n_total": int(n),
        "prior_years": prior_years,
        "train_years": train_years,
        "val_years": val_years,
        "test_years": test_years,
        "counts": {
            p: int((part == p).sum()) for p in ("prior_base", "train", "val", "test")
        },
        "positives": {
            "train_tuning": int(_to_numpy(bundle["y_train_tuning"])[part == "train"].sum()),
            "train_refit_2024": int(_to_numpy(bundle["y_train_refit_2024"])[part == "train"].sum()),
            "val": int(_to_numpy(bundle["y_val"])[part == "val"].sum()),
            "test": int(_to_numpy(bundle["y_test"])[part == "test"].sum()),
        },
        "lk_zero": {
            p: int((_to_numpy(bundle["kam_lengths"])[part == p] == 0).sum())
            for p in ("prior_base", "train", "val", "test")
        },
        "crid_aux_pos_counts_train": y_inq[part == "train"].sum(axis=0).astype(int).tolist(),
        "storage_backend": bundle.get("storage_backend", "pytorch"),
    }


def get_partition_indices(bundle: Dict[str, Any]) -> Dict[str, np.ndarray]:
    part = np.asarray(bundle["partition"])
    return {
        "train": np.where(part == "train")[0],
        "val": np.where(part == "val")[0],
        "test": np.where(part == "test")[0],
    }


def get_target_array(
    bundle: Dict[str, Any],
    partition_name: str,
    use_refit_2024_labels: bool = False,
) -> np.ndarray:
    if partition_name == "train":
        key = "y_train_refit_2024" if use_refit_2024_labels else "y_train_tuning"
    elif partition_name == "val":
        key = "y_val"
    elif partition_name == "test":
        key = "y_test"
    else:
        raise ValueError(f"Unsupported partition: {partition_name}")
    return _to_numpy(bundle[key]).astype(np.float32)


class E1Dataset(Dataset):
    """Memory-efficient slice dataset over `shared_bge_m3_2017_2024.pt`."""

    def __init__(
        self,
        bundle: Dict[str, Any],
        indices: np.ndarray,
        y_all: np.ndarray,
        include_aux: bool = False,
    ) -> None:
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is required to instantiate E1Dataset.")
        self.indices = np.asarray(indices, dtype=np.int64)
        self.include_aux = bool(include_aux)

        # Keep embeddings in compact fp16 on CPU to minimize Mac/Windows RAM footprint
        self.e_mda = _to_numpy(bundle["e_mda"])
        self.mda_mask = _to_numpy(bundle["mda_mask"])
        self.e_kam_spec = _to_numpy(bundle["e_kam_spec"])
        self.kam_mask = _to_numpy(bundle["kam_mask"])
        self.rho_self_mean = _to_numpy(bundle["rho_self_mean"]).astype(np.float32)
        self.rho_peer_mean = _to_numpy(bundle["rho_peer_mean"]).astype(np.float32)
        self.x_fin = _to_numpy(bundle["x_fin"]).astype(np.float32)
        self.x_gov = _to_numpy(bundle["x_gov"]).astype(np.float32)
        self.y = np.asarray(y_all, dtype=np.float32)

        if self.include_aux:
            self.y_inq_aux = _to_numpy(bundle["y_inq_aux"]).astype(np.float32)
            self.inq_aux_mask = _to_numpy(bundle["inq_aux_mask"]).astype(bool)
        else:
            self.y_inq_aux = None
            self.inq_aux_mask = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, Any]:
        idx = int(self.indices[item])
        sample: Dict[str, Any] = {
            "e_mda": torch.from_numpy(self.e_mda[idx]),  # float16
            "mda_mask": torch.from_numpy(self.mda_mask[idx].astype(bool)),
            "e_kam_spec": torch.from_numpy(self.e_kam_spec[idx]),  # float16
            "kam_mask": torch.from_numpy(self.kam_mask[idx].astype(bool)),
            "rho_self_mean": torch.tensor(self.rho_self_mean[idx], dtype=torch.float32),
            "rho_peer_mean": torch.tensor(self.rho_peer_mean[idx], dtype=torch.float32),
            "x_fin": torch.from_numpy(self.x_fin[idx]),
            "x_gov": torch.from_numpy(self.x_gov[idx]),
            "y": torch.tensor(self.y[idx], dtype=torch.float32),
            "row_idx": torch.tensor(idx, dtype=torch.long),
        }
        if self.include_aux and self.y_inq_aux is not None and self.inq_aux_mask is not None:
            sample["y_inq_aux"] = torch.from_numpy(self.y_inq_aux[idx])
            sample["inq_aux_mask"] = torch.tensor(bool(self.inq_aux_mask[idx]), dtype=torch.bool)
        return sample
