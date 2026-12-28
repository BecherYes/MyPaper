"""CPA-auditable red-flag evidence card utilities for DeBoil-EDL."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def build_evidence_cards(
    stkcd: List[str],
    year: np.ndarray,
    prob: np.ndarray,
    u_fused: np.ndarray,
    conflict_vec: np.ndarray,
    a_null_per_seg: np.ndarray,
    mda_mask: np.ndarray,
    rho_self: np.ndarray,
    rho_peer: np.ndarray,
    kam_mask: np.ndarray,
    top_k: int = 20,
) -> List[Dict[str, Any]]:
    """Build structured top-k CPA review cards without modifying raw texts."""
    order = np.argsort(-prob, kind="mergesort")[: max(1, min(int(top_k), len(prob)))]
    cards: List[Dict[str, Any]] = []
    for rank, idx in enumerate(order, start=1):
        i = int(idx)
        valid_m = np.where(mda_mask[i].astype(bool))[0]
        if len(valid_m) > 0:
            esc = a_null_per_seg[i, valid_m]
            top_m_local = np.argsort(-esc)[:3]
            top_mda_segs = [
                {"seg_idx": int(valid_m[j]), "a_null_escape": float(esc[j])}
                for j in top_m_local
            ]
        else:
            top_mda_segs = []

        valid_k = np.where(kam_mask[i].astype(bool))[0]
        kam_items = [
            {
                "kam_idx": int(k),
                "rho_self": float(rho_self[i, k]),
                "rho_peer": float(rho_peer[i, k]),
                "spec_energy": float(max(0.0, 1.0 - rho_self[i, k] - rho_peer[i, k])),
            }
            for k in valid_k
        ]

        cards.append(
            {
                "rank": rank,
                "stkcd": str(stkcd[i]),
                "year": int(year[i]),
                "p_hat": float(prob[i]),
                "u_fused": float(u_fused[i]),
                "conflict_vec": [float(v) for v in conflict_vec[i]],
                "top_unaddressed_mda_segments": top_mda_segs,
                "kam_boilerplate_breakdown": kam_items,
            }
        )
    return cards
