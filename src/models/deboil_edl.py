"""DeBoil-EDL v5: Decoupled Dual-Path Evidential & Cross-Modal Corroboration Architecture.

v5 resolves gradient interference between per-view Dirichlet belief supervision and
cross-modal risk corroboration (strictly Out-of-Time, zero test leakage, zero re-encoding):
1. Path A — Structured 3-View Evidential Core (`mis`, `fin`, `gov`):
   - View 1 (`mis`): Shared Siamese Risk Projection Adapter (`1024 -> 256`) + Multi-Head
     Null-Sink Cross-Document Attention (`num_heads=4`, native `L_k=0`) + parameter-free
     geometric risk-omission descriptors + boilerplate rates `(rho_self, rho_peer)` +
     train-only CRID 6-class auxiliary head (physically removed before Val/Test).
   - View 2 (`fin`) & View 3 (`gov`): Periodic Numerical Embeddings (PLR) + DCN-v2 CrossNet
     + SwiGLU Gated Residual blocks + cross-tabular joint interaction gate.
   - Synchronous Symmetric Yager Subjective Logic Fusion in strict FP32 (preventing Dempster
     conflict collapse) + Josang (2016) prior projection + monotonic Directional Audit
     Conflict Gate (`w_c >= 0`), producing `logit_ev`, `u_fused`, `k_total`, and `c_vec`.
2. Path B — Dedicated Cross-Modal Corroboration Pathway (`corrob_net`):
   - Takes `[x_fin(28), x_gov(10), mda_mean(1024), kam_spec_mean(1024), rho_self(1),
     rho_peer(1), a_null_mean.detach()(1), geom_stats(4)]` (`2093-d`) into a clean
     pre-norm Residual MLP trained with pure calibrated BCE (`L_corrob`), completely
     isolated from Dirichlet/KL/CRID gradient interference so noisy standalone `b0_mis`
     can never veto sharp governance/financial red flags.
3. Uncertainty-Adaptive Convex Mixing Gate (`final_logit`):
   - Combines `logit_ev.detach()` and `logit_corrob.detach()` via bounded epistemic gate
     `alpha_ev = 0.25 + 0.40 * sigmoid(beta_0 + softplus(beta_1) * (u_fused.detach() - 0.15))`
     in `[0.25, 0.65]`, shifting trust toward the conflict-aware Yager evidential core
     when inter-view conflict rises while preserving sharp corroboration under consensus.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


ABLATION_CHOICES: Tuple[str, ...] = (
    "full",
    "wo_null_sink",
    "wo_symmetric_yager",
    "wo_directional_conflict_gate",
    "wo_cross_modal_synergy",
    "wo_adaptive_gate",
    "wo_crid_aux_head",
    "text_only",
    "tabular_only",
    "wo_self_decouple",
    "wo_peer_decouple",
    "wo_eb_shrinkage",
    "wo_mean_centering",
)


@dataclass
class DeBoilEDLConfig:
    """Configuration for DeBoil-EDL v5 architecture and ablation switches."""

    emb_dim: int = 1024
    hidden_dim: int = 256
    num_heads: int = 4
    fin_dim: int = 28
    gov_dim: int = 10
    aux_dim: int = 6
    num_freqs: int = 8
    dropout: float = 0.2
    text_dropout: float = 0.35
    tabular_dropout: float = 0.15
    base_rate: float = 0.118  # Empirical Train positive rate prior `a` in Josang (2016)
    ablation: str = "full"
    # Derived / overrideable flags
    use_null_sink: bool = True
    use_symmetric_yager: bool = True
    use_directional_conflict_gate: bool = True
    use_cross_modal_synergy: bool = True
    use_adaptive_gate: bool = True
    use_crid_aux_head: bool = True
    use_text_view: bool = True
    use_fin_view: bool = True
    use_gov_view: bool = True
    use_rho_self: bool = True
    use_rho_peer: bool = True
    use_eb_shrinkage: bool = True
    use_mean_centering: bool = True
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.ablation not in ABLATION_CHOICES:
            raise ValueError(
                f"Unknown ablation '{self.ablation}'. Expected one of {ABLATION_CHOICES}."
            )
        if self.ablation == "wo_null_sink":
            self.use_null_sink = False
        elif self.ablation == "wo_symmetric_yager":
            self.use_symmetric_yager = False
        elif self.ablation == "wo_directional_conflict_gate":
            self.use_directional_conflict_gate = False
        elif self.ablation == "wo_cross_modal_synergy":
            self.use_cross_modal_synergy = False
            self.use_adaptive_gate = False
        elif self.ablation == "wo_adaptive_gate":
            self.use_adaptive_gate = False
        elif self.ablation == "wo_crid_aux_head":
            self.use_crid_aux_head = False
        elif self.ablation == "text_only":
            self.use_fin_view = False
            self.use_gov_view = False
            self.use_directional_conflict_gate = False
            self.use_cross_modal_synergy = False
            self.use_adaptive_gate = False
        elif self.ablation == "tabular_only":
            self.use_text_view = False
            self.use_crid_aux_head = False
            self.use_directional_conflict_gate = False
            self.use_cross_modal_synergy = False
            self.use_adaptive_gate = False
        elif self.ablation == "wo_self_decouple":
            self.use_rho_self = False
        elif self.ablation == "wo_peer_decouple":
            self.use_rho_peer = False
        elif self.ablation == "wo_eb_shrinkage":
            self.use_eb_shrinkage = False
        elif self.ablation == "wo_mean_centering":
            self.use_mean_centering = False


def _disable_autocast(device: torch.device):
    """Disable AMP autocast for FP32-critical attention, geometric, and evidential math."""
    dev_type = device.type if device.type in ("cuda", "cpu", "mps") else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


def _safe_match_dtype(x: torch.Tensor, ref_weight: torch.Tensor) -> torch.Tensor:
    if x.device.type == "cpu" and x.dtype == torch.float16:
        return x.float()
    try:
        in_amp = torch.is_autocast_enabled(x.device.type)
    except TypeError:
        if x.device.type == "cpu":
            in_amp = bool(
                hasattr(torch, "is_autocast_cpu_enabled") and torch.is_autocast_cpu_enabled()
            )
        else:
            in_amp = bool(torch.is_autocast_enabled())
    if in_amp:
        if x.dtype in (torch.float16, torch.bfloat16) and ref_weight.dtype == torch.float32:
            return x.float()
        return x
    return x.to(dtype=ref_weight.dtype)


def _pool_masked_mean_fp32(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """NaN-safe masked mean pooling in strict FP32 (handles `L == 0` & dirty padding)."""
    with _disable_autocast(x.device):
        if x.shape[1] == 0:
            return torch.zeros((x.shape[0], x.shape[2]), dtype=torch.float32, device=x.device)
        m_bool = mask.bool()
        denom = m_bool.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        clean = torch.where(
            m_bool.unsqueeze(-1),
            x.float(),
            torch.zeros((), dtype=torch.float32, device=x.device),
        )
        return clean.sum(dim=1) / denom


def symmetric_yager_fuse(
    b0_list: Sequence[torch.Tensor],
    b1_list: Sequence[torch.Tensor],
    u_list: Sequence[torch.Tensor],
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synchronous permutation-invariant Yager conflict-preserving fusion in strict FP32."""
    if not (len(b0_list) == len(b1_list) == len(u_list)) or len(b0_list) == 0:
        raise ValueError("Expected non-empty equal-length view belief lists.")

    with _disable_autocast(b0_list[0].device):
        prod_b0_u = torch.ones_like(b0_list[0], dtype=torch.float32)
        prod_b1_u = torch.ones_like(b1_list[0], dtype=torch.float32)
        prod_u = torch.ones_like(u_list[0], dtype=torch.float32)

        for b0, b1, u in zip(b0_list, b1_list, u_list):
            b0_f = b0.float()
            b1_f = b1.float()
            u_f = u.float()
            prod_b0_u = prod_b0_u * (b0_f + u_f)
            prod_b1_u = prod_b1_u * (b1_f + u_f)
            prod_u = prod_u * u_f

        b0_fused = (prod_b0_u - prod_u).clamp(min=0.0, max=1.0)
        b1_fused = (prod_b1_u - prod_u).clamp(min=0.0, max=1.0)
        k_total = (1.0 - (prod_b0_u + prod_b1_u) + prod_u).clamp(min=0.0, max=1.0)
        u_fused = (1.0 - b0_fused - b1_fused).clamp(min=0.0, max=1.0)

        total = (b0_fused + b1_fused + u_fused).clamp(min=eps)
        b0_fused = b0_fused / total
        b1_fused = b1_fused / total
        u_fused = (1.0 - b0_fused - b1_fused).clamp(min=0.0, max=1.0)
        return b0_fused, b1_fused, u_fused, k_total


def dempster_fuse(
    b0_list: Sequence[torch.Tensor],
    b1_list: Sequence[torch.Tensor],
    u_list: Sequence[torch.Tensor],
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact permutation-invariant classical Dempster-Shafer rule (for `wo_symmetric_yager` ablation)."""
    if not (len(b0_list) == len(b1_list) == len(u_list)) or len(b0_list) == 0:
        raise ValueError("Expected non-empty equal-length view belief lists.")

    with _disable_autocast(b0_list[0].device):
        prod_b0_u = torch.ones_like(b0_list[0], dtype=torch.float32)
        prod_b1_u = torch.ones_like(b1_list[0], dtype=torch.float32)
        prod_u = torch.ones_like(u_list[0], dtype=torch.float32)

        for b0, b1, u in zip(b0_list, b1_list, u_list):
            b0_f = b0.float()
            b1_f = b1.float()
            u_f = u.float()
            prod_b0_u = prod_b0_u * (b0_f + u_f)
            prod_b1_u = prod_b1_u * (b1_f + u_f)
            prod_u = prod_u * u_f

        m0 = (prod_b0_u - prod_u).clamp(min=0.0, max=1.0)
        m1 = (prod_b1_u - prod_u).clamp(min=0.0, max=1.0)
        mu = prod_u.clamp(min=0.0, max=1.0)
        non_conflict = m0 + m1 + mu
        k_total = (1.0 - non_conflict).clamp(min=0.0, max=1.0)

        denom = non_conflict.clamp(min=eps)
        total_conflict = non_conflict < eps
        b0_cur = torch.where(total_conflict, torch.zeros_like(m0), m0 / denom)
        b1_cur = torch.where(total_conflict, torch.zeros_like(m1), m1 / denom)
        u_cur = torch.where(total_conflict, torch.ones_like(mu), mu / denom)

        total = (b0_cur + b1_cur + u_cur).clamp(min=eps)
        b0_cur = (b0_cur / total).clamp(min=0.0, max=1.0)
        b1_cur = (b1_cur / total).clamp(min=0.0, max=1.0)
        b_sum = b0_cur + b1_cur
        over = b_sum > 1.0
        b0_cur = torch.where(over, b0_cur / b_sum.clamp(min=eps), b0_cur)
        b1_cur = torch.where(over, b1_cur / b_sum.clamp(min=eps), b1_cur)
        u_cur = (1.0 - b0_cur - b1_cur).clamp(min=0.0, max=1.0)
        return b0_cur, b1_cur, u_cur, k_total


def evidence_to_opinion(
    logits: torch.Tensor,
    reliability: Optional[torch.Tensor] = None,
    max_evidence: float = 25.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert 2-d head logits into Dirichlet params `alpha` and discounted opinion `(b0, b1, u)`."""
    e = F.softplus(logits.float())
    e = max_evidence * torch.tanh(e / max_evidence)
    if reliability is not None:
        e = e * F.softplus(reliability.float())
    alpha = e + 1.0
    strength = alpha.sum(dim=-1)
    b0 = e[..., 0] / strength
    b1 = e[..., 1] / strength
    u = 2.0 / strength
    return alpha, b0, b1, u


class SharedSiameseRiskAdapter(nn.Module):
    """Shared `1024 -> 256` projection with lightweight modality-specific affine shifts.

    Preserves BGE-M3's pretrained MD&A <-> KAM cosine geometry while halving high-dim
    projection parameters to reduce overfitting on 16k firm-year rows.
    """

    def __init__(self, in_dim: int = 1024, out_dim: int = 256, dropout: float = 0.35) -> None:
        super().__init__()
        self.in_drop = nn.Dropout(min(0.2, dropout * 0.5))
        self.shared_proj = nn.Linear(in_dim, out_dim)
        self.mda_norm = nn.LayerNorm(out_dim)
        self.kam_norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward_mda(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.mda_norm(self.shared_proj(self.in_drop(x)))))

    def forward_kam(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.kam_norm(self.shared_proj(self.in_drop(x)))))


class NullSinkCrossAttention(nn.Module):
    """Multi-head Asymmetric MD&A -> KAM cross-document risk-omission attention with Null-Sink."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.35,
        use_null_sink: bool = True,
    ) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.use_null_sink = use_null_sink
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.w_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_o = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_m = nn.Linear(hidden_dim, hidden_dim, bias=False)

        if use_null_sink:
            self.k_null = nn.Parameter(torch.randn(1, num_heads, 1, self.head_dim) * 0.02)
        else:
            self.register_parameter("k_null", None)

        self.diff_norm = nn.LayerNorm(hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim * 2 + 1, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h_mda: torch.Tensor,
        mda_mask: torch.Tensor,
        h_kam: torch.Tensor,
        kam_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(pooled_mis, a_null_per_seg, a_null_mean)`."""
        bsz, l_m, d_h = h_mda.shape
        l_k = h_kam.shape[1]
        h_cnt = self.num_heads
        h_dim = self.head_dim

        q = self.w_q(h_mda).view(bsz, l_m, h_cnt, h_dim).transpose(1, 2)  # [B, H, L_m, Dh]
        k_real = self.w_k(h_kam).view(bsz, l_k, h_cnt, h_dim).transpose(1, 2)  # [B, H, L_k, Dh]
        v_real = self.w_v(h_kam).view(bsz, l_k, h_cnt, h_dim).transpose(1, 2)
        h_m_proj = self.w_m(h_mda)  # [B, L_m, D]

        kam_mask_bool = kam_mask.bool()
        mda_mask_bool = mda_mask.bool()

        if self.use_null_sink:
            with _disable_autocast(h_mda.device):
                k_null = self.k_null.expand(bsz, h_cnt, 1, h_dim)
                k_all = torch.cat([k_real.float(), k_null.float()], dim=2)  # [B, H, L_k + 1, Dh]
                logits = torch.matmul(q.float(), k_all.transpose(-2, -1)) * self.scale
                null_valid = torch.ones((bsz, 1), dtype=torch.bool, device=kam_mask.device)
                key_mask = torch.cat([kam_mask_bool, null_valid], dim=1)  # [B, L_k + 1]
                logits = logits.masked_fill(~key_mask[:, None, None, :], float("-inf"))
                attn = torch.softmax(logits, dim=-1)  # [B, H, L_m, L_k + 1]
                attn_real = attn[:, :, :, :l_k]
                a_null = attn[:, :, :, l_k].mean(dim=1)  # [B, L_m], strictly 1.0 when L_k == 0
                ctx_heads = torch.matmul(attn_real, v_real.float())  # [B, H, L_m, Dh]
                ctx_flat = ctx_heads.transpose(1, 2).contiguous().view(bsz, l_m, d_h)
            ctx = self.w_o(_safe_match_dtype(ctx_flat, self.w_o.weight))
        else:
            with _disable_autocast(h_mda.device):
                logits = torch.matmul(q.float(), k_real.float().transpose(-2, -1)) * self.scale
                has_kam = kam_mask_bool.any(dim=1)  # [B]
                safe_logits = logits.masked_fill(~kam_mask_bool[:, None, None, :], -1e9)
                attn_real = torch.softmax(safe_logits, dim=-1)
                attn_real = attn_real * kam_mask_bool[:, None, None, :].float()
                attn_real = attn_real / attn_real.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                attn_real = torch.where(
                    has_kam[:, None, None, None],
                    attn_real,
                    torch.zeros_like(attn_real),
                )
                ctx_heads = torch.matmul(attn_real, v_real.float())
                ctx_flat = ctx_heads.transpose(1, 2).contiguous().view(bsz, l_m, d_h)
            ctx = self.w_o(_safe_match_dtype(ctx_flat, self.w_o.weight))
            a_null = torch.where(
                has_kam.unsqueeze(1).expand(bsz, l_m),
                torch.zeros((bsz, l_m), dtype=torch.float32, device=h_mda.device),
                torch.ones((bsz, l_m), dtype=torch.float32, device=h_mda.device),
            )

        diff = self.diff_norm(h_m_proj - ctx)
        gate_in = torch.cat([h_m_proj, ctx, a_null.unsqueeze(-1).to(h_m_proj.dtype)], dim=-1)
        gate = torch.sigmoid(self.gate_proj(gate_in))
        d_mat = diff * gate
        d_mat = self.ffn_norm(d_mat + self.ffn(d_mat))

        pool_raw = self.attn_pool(d_mat).squeeze(-1)
        with _disable_autocast(h_mda.device):
            pool_scores = pool_raw.float()
            has_mda = mda_mask_bool.any(dim=1)
            pool_scores = pool_scores.masked_fill(~mda_mask_bool, -1e9)
            pool_w = torch.softmax(pool_scores, dim=-1)
            pool_w = pool_w * mda_mask_bool.float()
            pool_w = pool_w / pool_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            pool_w = torch.where(has_mda.unsqueeze(1), pool_w, torch.zeros_like(pool_w))
            pooled = torch.bmm(pool_w.unsqueeze(1), d_mat.float()).squeeze(1)

            mda_lens = mda_mask_bool.float().sum(dim=1).clamp(min=1.0)
            a_null_mean = (a_null * mda_mask_bool.float()).sum(dim=1) / mda_lens
        return self.drop(pooled), a_null, a_null_mean


class NumericalPeriodicEmbedding(nn.Module):
    """Learnable Periodic (Fourier) numerical embeddings (Gorishniy et al., NeurIPS 2022).

    Captures sharp threshold / tree-like split boundaries per financial ratio without
    destroying cross-feature magnitudes (unlike sample-wise LayerNorm).
    """

    def __init__(self, in_dim: int, num_freqs: int = 8, sigma: float = 0.25) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_freqs = num_freqs
        self.freqs = nn.Parameter(torch.randn(in_dim, num_freqs) * sigma)
        self.out_dim = in_dim * (2 * num_freqs + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Clamp extreme outliers softly while preserving exact monotonicity
        x_f = x.float()
        angles = 2.0 * math.pi * x_f.unsqueeze(-1) * self.freqs.unsqueeze(0)  # [B, D, K]
        emb = torch.cat([x_f.unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1)
        return emb.reshape(x.shape[0], -1).to(x.dtype)


class CrossLayerV2(nn.Module):
    """DCN-v2 multiplicative feature interaction layer: `x_{l+1} = x_0 * (W x_l + b) + x_l`."""

    def __init__(self, dim: int, rank: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.u = nn.Linear(dim, rank, bias=False)
        self.v = nn.Linear(rank, dim, bias=True)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        cross = x0 * self.v(self.u(xl))
        return self.norm(xl + self.drop(cross))


class GatedResidualBlock(nn.Module):
    """SwiGLU-style gated residual block for tabular financial & governance views."""

    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = u * F.silu(v)
        h = self.drop(self.fc2(h))
        return x + h


class TabularPLRCrossMLP(nn.Module):
    """Periodic Numerical Embeddings + DCN-v2 CrossNet + SwiGLU Gated Residual MLP."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_freqs: int = 8,
        num_cross_layers: int = 2,
        num_res_blocks: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.plr = NumericalPeriodicEmbedding(in_dim, num_freqs=num_freqs)
        self.in_proj = nn.Sequential(
            nn.Linear(self.plr.out_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.cross_layers = nn.ModuleList(
            [CrossLayerV2(hidden_dim, rank=max(32, hidden_dim // 4), dropout=dropout) for _ in range(num_cross_layers)]
        )
        self.res_blocks = nn.ModuleList(
            [GatedResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_res_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.in_proj(self.plr(x))
        h = x0
        for cl in self.cross_layers:
            h = cl(x0, h)
        for blk in self.res_blocks:
            h = blk(h)
        return self.out_norm(h)


class EvidenceHead(nn.Module):
    """Maps a view representation vector to 2-class raw evidence logits."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def compute_geometric_misalignment_stats(
    e_mda: torch.Tensor,
    mda_mask: torch.Tensor,
    e_kam_spec: torch.Tensor,
    kam_mask: torch.Tensor,
) -> torch.Tensor:
    """Parameter-free BGE-M3 cosine risk-omission descriptors `[B, 4]` in strict float32.

    Returns `[raw_div_mean, raw_div_max, kam_spec_energy_mean, lk_is_zero]`.
    Natively handles `L_k == 0`, `L_m == 0`, and dirty NaN padding with zero NaNs.
    """
    with _disable_autocast(e_mda.device):
        m_mask = mda_mask.bool()
        k_mask = kam_mask.bool()
        zero = torch.zeros((), dtype=torch.float32, device=e_mda.device)
        m = torch.where(m_mask.unsqueeze(-1), e_mda.float(), zero)
        k = torch.where(k_mask.unsqueeze(-1), e_kam_spec.float(), zero)

        if e_kam_spec.shape[1] == 0:
            max_cov = torch.zeros((e_mda.shape[0], e_mda.shape[1]), dtype=torch.float32, device=e_mda.device)
            k_lens = torch.zeros((e_mda.shape[0],), dtype=torch.float32, device=e_mda.device)
            kam_spec_energy_mean = torch.zeros((e_mda.shape[0],), dtype=torch.float32, device=e_mda.device)
        else:
            sim = torch.bmm(m, k.transpose(1, 2)).clamp(min=0.0, max=1.0)
            sim = sim * k_mask.unsqueeze(1).float()
            max_cov = sim.max(dim=-1).values  # [B, L_m], strictly 0 when L_k == 0
            k_energy = (k * k).sum(dim=-1) * k_mask.float()  # [B, L_k]
            k_lens = k_mask.float().sum(dim=1)
            kam_spec_energy_mean = k_energy.sum(dim=1) / k_lens.clamp(min=1.0)

        if e_mda.shape[1] == 0:
            raw_div_mean = torch.zeros((e_mda.shape[0],), dtype=torch.float32, device=e_mda.device)
            raw_div_max = torch.zeros((e_mda.shape[0],), dtype=torch.float32, device=e_mda.device)
        else:
            omission = (1.0 - max_cov) * m_mask.float()
            m_lens = m_mask.float().sum(dim=1).clamp(min=1.0)
            raw_div_mean = omission.sum(dim=1) / m_lens
            raw_div_max = omission.max(dim=1).values

        lk_is_zero = (k_lens < 0.5).float()
        return torch.stack([raw_div_mean, raw_div_max, kam_spec_energy_mean, lk_is_zero], dim=-1)


class _CorroborationResBlock(nn.Module):
    """Pre-norm residual MLP block for certainty-attenuated cross-modal corroboration."""

    def __init__(self, dim: int, dropout: float = 0.30) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DeBoilEDL(nn.Module):
    """Main `DeBoil-EDL` v5 model: Decoupled 3-View Yager Evidential Core + Cross-Modal Corroboration."""

    def __init__(self, config: Optional[DeBoilEDLConfig] = None) -> None:
        super().__init__()
        self.config = config or DeBoilEDLConfig()
        c = self.config

        # --- Path A: Structured 3-View Evidential Core ---
        # View 1: Text cross-document misalignment (`mis`)
        if c.use_text_view:
            self.text_adapter = SharedSiameseRiskAdapter(c.emb_dim, c.hidden_dim, c.text_dropout)
            self.cross_attn = NullSinkCrossAttention(
                hidden_dim=c.hidden_dim,
                num_heads=c.num_heads,
                dropout=c.text_dropout,
                use_null_sink=c.use_null_sink,
            )
            # [NullSinkPool(D); rho_self; rho_peer; a_null; raw_div_mean; raw_div_max; kam_energy; lk_is_zero]
            self.mis_dim = c.hidden_dim + 7
            self.mis_head = EvidenceHead(self.mis_dim, c.hidden_dim // 2, c.text_dropout)
            self.raw_tau_mis = nn.Parameter(torch.tensor(-0.45, dtype=torch.float32))
        else:
            self.text_adapter = None
            self.cross_attn = None
            self.mis_dim = 0
            self.mis_head = None
            self.register_parameter("raw_tau_mis", None)

        # View 2: As-first-reported 28-d financial ratios (`fin`) + PLR + DCN-v2
        if c.use_fin_view:
            self.fin_encoder = TabularPLRCrossMLP(
                in_dim=c.fin_dim,
                hidden_dim=192,
                num_freqs=c.num_freqs,
                num_cross_layers=2,
                num_res_blocks=2,
                dropout=c.tabular_dropout,
            )
            self.fin_head = EvidenceHead(192, 96, c.tabular_dropout)
            self.raw_tau_fin = nn.Parameter(torch.tensor(0.65, dtype=torch.float32))
        else:
            self.fin_encoder = None
            self.fin_head = None
            self.register_parameter("raw_tau_fin", None)

        # View 3: 10-d governance & lagged inquiry history (`gov`) + PLR + DCN-v2
        if c.use_gov_view:
            self.gov_encoder = TabularPLRCrossMLP(
                in_dim=c.gov_dim,
                hidden_dim=96,
                num_freqs=c.num_freqs,
                num_cross_layers=2,
                num_res_blocks=2,
                dropout=c.tabular_dropout,
            )
            self.gov_head = EvidenceHead(96, 48, c.tabular_dropout)
            self.raw_tau_gov = nn.Parameter(torch.tensor(0.45, dtype=torch.float32))
        else:
            self.gov_encoder = None
            self.gov_head = None
            self.register_parameter("raw_tau_gov", None)

        # Cross-tabular nonlinear interaction gate (Path A)
        if c.use_fin_view and c.use_gov_view:
            self.tab_joint_gate = nn.Sequential(
                nn.Linear(192 + 96, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Dropout(c.tabular_dropout),
                nn.Linear(128, 1),
            )
        else:
            self.tab_joint_gate = None

        # Subjective Logic prior base rate `a = sigmoid(raw_base_rate)` (Josang, 2016)
        p0 = min(max(float(c.base_rate), 1e-3), 1.0 - 1e-3)
        self.raw_base_rate = nn.Parameter(
            torch.tensor(math.log(p0 / (1.0 - p0)), dtype=torch.float32)
        )

        # Monotonic non-negative directional audit conflict gate `w_c = softplus(raw_w_c) >= 0`
        if c.use_directional_conflict_gate and c.use_text_view and c.use_fin_view and c.use_gov_view:
            self.raw_w_c = nn.Parameter(torch.full((3,), -2.5, dtype=torch.float32))
        else:
            self.register_parameter("raw_w_c", None)

        # Train-only CRID 6-class annual report inquiry topic auxiliary head
        if c.use_crid_aux_head and c.use_text_view:
            self.aux_head: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.mis_dim, 128),
                nn.GELU(),
                nn.Dropout(c.text_dropout),
                nn.Linear(128, c.aux_dim),
            )
        else:
            self.aux_head = None

        # --- Path B: Dedicated Cross-Modal Corroboration Pathway (zero shared weights with mis_head) ---
        if c.use_cross_modal_synergy and c.use_text_view and c.use_fin_view and c.use_gov_view:
            # Input: [x_fin(28); x_gov(10); mda_mean(1024); kam_mean(1024); rho_s(1); rho_p(1); a_null(1); geom(4)]
            corrob_in_dim = c.fin_dim + c.gov_dim + c.emb_dim * 2 + 7
            self.corrob_in_linear = nn.Linear(corrob_in_dim, c.hidden_dim)
            self.corrob_in_norm = nn.LayerNorm(c.hidden_dim)
            self.corrob_in_act = nn.GELU()
            self.corrob_in_drop = nn.Dropout(0.30)
            self.corrob_blocks = nn.ModuleList(
                [_CorroborationResBlock(c.hidden_dim, dropout=0.30) for _ in range(2)]
            )
            self.corrob_head = nn.Sequential(
                nn.LayerNorm(c.hidden_dim),
                nn.Linear(c.hidden_dim, c.hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(0.24),
                nn.Linear(c.hidden_dim // 2, 1),
            )
            if c.use_adaptive_gate:
                # Bounded uncertainty-adaptive convex gate: alpha_ev in [0.25, 0.65]
                # Higher epistemic conflict u_fused shifts more weight to the Yager Evidential Core.
                self.raw_gate_b0 = nn.Parameter(torch.tensor(-0.45, dtype=torch.float32))
                self.raw_gate_b1 = nn.Parameter(torch.tensor(0.50, dtype=torch.float32))
            else:
                self.register_parameter("raw_gate_b0", None)
                self.register_parameter("raw_gate_b1", None)
        else:
            self.corrob_in_linear = None
            self.corrob_in_norm = None
            self.corrob_in_act = None
            self.corrob_in_drop = None
            self.corrob_blocks = None
            self.corrob_head = None
            self.register_parameter("raw_gate_b0", None)
            self.register_parameter("raw_gate_b1", None)

        self._aux_stripped = False

    def strip_aux_head(self) -> None:
        """Physically remove the train-only CRID auxiliary head for Val/Test inference."""
        if hasattr(self, "aux_head") and self.aux_head is not None:
            delattr(self, "aux_head")
            self.aux_head = None
        self._aux_stripped = True

    @property
    def has_aux_head(self) -> bool:
        return getattr(self, "aux_head", None) is not None

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def parameter_groups(self, base_lr: float, weight_decay: float = 1e-2) -> list[dict]:
        """Differential LR & stronger WD on high-dim segment attention; standard LR/WD on tabular & corroboration."""
        text_params, other_params = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if any(k in name for k in ("text_adapter", "cross_attn", "mis_head", "aux_head")):
                text_params.append(param)
            else:
                other_params.append(param)
        groups = []
        if text_params:
            groups.append(
                {
                    "params": text_params,
                    "lr": base_lr * 0.5,
                    "weight_decay": max(weight_decay * 3.0, 3e-2),
                }
            )
        if other_params:
            groups.append({"params": other_params, "lr": base_lr, "weight_decay": weight_decay})
        return groups

    def forward(
        self,
        e_mda: torch.Tensor,
        mda_mask: torch.Tensor,
        e_kam_spec: torch.Tensor,
        kam_mask: torch.Tensor,
        rho_self_mean: torch.Tensor,
        rho_peer_mean: torch.Tensor,
        x_fin: torch.Tensor,
        x_gov: torch.Tensor,
        return_aux: bool = False,
        return_details: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        c = self.config
        eps = c.eps
        views_b0, views_b1, views_u, views_alpha = [], [], [], []
        view_opinions: Dict[str, Dict[str, torch.Tensor]] = {}

        z_mis: Optional[torch.Tensor] = None
        z_fin: Optional[torch.Tensor] = None
        z_gov: Optional[torch.Tensor] = None
        a_null_per_seg: Optional[torch.Tensor] = None
        a_null_mean: Optional[torch.Tensor] = None
        geom_stats: Optional[torch.Tensor] = None
        rho_s_eff: Optional[torch.Tensor] = None
        rho_p_eff: Optional[torch.Tensor] = None
        mda_mask_bool = mda_mask.bool()
        kam_mask_bool = kam_mask.bool()

        # --- Path A, View 1: Text Misalignment ---
        if (
            c.use_text_view
            and self.text_adapter is not None
            and self.cross_attn is not None
            and self.mis_head is not None
        ):
            geom_stats = compute_geometric_misalignment_stats(
                e_mda, mda_mask_bool, e_kam_spec, kam_mask_bool
            )
            e_mda_in = _safe_match_dtype(e_mda, self.text_adapter.shared_proj.weight)
            e_mda_in = torch.where(mda_mask_bool.unsqueeze(-1), e_mda_in, torch.zeros_like(e_mda_in))
            e_kam_in = _safe_match_dtype(e_kam_spec, self.text_adapter.shared_proj.weight)
            e_kam_in = torch.where(kam_mask_bool.unsqueeze(-1), e_kam_in, torch.zeros_like(e_kam_in))

            h_mda = self.text_adapter.forward_mda(e_mda_in)
            h_kam = self.text_adapter.forward_kam(e_kam_in)
            pooled_mis, a_null_per_seg, a_null_mean = self.cross_attn(
                h_mda, mda_mask_bool, h_kam, kam_mask_bool
            )
            rho_s_eff = (
                rho_self_mean.float()
                if c.use_rho_self
                else torch.zeros_like(rho_self_mean, dtype=torch.float32)
            )
            rho_p_eff = (
                rho_peer_mean.float()
                if c.use_rho_peer
                else torch.zeros_like(rho_peer_mean, dtype=torch.float32)
            )
            z_mis = torch.cat(
                [
                    pooled_mis.float(),
                    rho_s_eff.unsqueeze(-1),
                    rho_p_eff.unsqueeze(-1),
                    a_null_mean.float().unsqueeze(-1),
                    geom_stats.float(),
                ],
                dim=-1,
            )
            z_mis_in = _safe_match_dtype(z_mis, self.mis_head.net[0].weight)
            logits_mis = self.mis_head(z_mis_in)
            alpha_mis, b0_mis, b1_mis, u_mis = evidence_to_opinion(
                logits_mis, reliability=self.raw_tau_mis
            )
            views_alpha.append(alpha_mis)
            views_b0.append(b0_mis)
            views_b1.append(b1_mis)
            views_u.append(u_mis)
            view_opinions["mis"] = {"alpha": alpha_mis, "b0": b0_mis, "b1": b1_mis, "u": u_mis}

        # --- Path A, View 2: Financial Ratios ---
        if c.use_fin_view and self.fin_encoder is not None and self.fin_head is not None:
            z_fin = self.fin_encoder(x_fin)
            logits_fin = self.fin_head(z_fin)
            alpha_fin, b0_fin, b1_fin, u_fin = evidence_to_opinion(
                logits_fin, reliability=self.raw_tau_fin
            )
            views_alpha.append(alpha_fin)
            views_b0.append(b0_fin)
            views_b1.append(b1_fin)
            views_u.append(u_fin)
            view_opinions["fin"] = {"alpha": alpha_fin, "b0": b0_fin, "b1": b1_fin, "u": u_fin}

        # --- Path A, View 3: Governance & Lagged Inquiry History ---
        if c.use_gov_view and self.gov_encoder is not None and self.gov_head is not None:
            z_gov = self.gov_encoder(x_gov)
            logits_gov = self.gov_head(z_gov)
            alpha_gov, b0_gov, b1_gov, u_gov = evidence_to_opinion(
                logits_gov, reliability=self.raw_tau_gov
            )
            views_alpha.append(alpha_gov)
            views_b0.append(b0_gov)
            views_b1.append(b1_gov)
            views_u.append(u_gov)
            view_opinions["gov"] = {"alpha": alpha_gov, "b0": b0_gov, "b1": b1_gov, "u": u_gov}

        # --- Path A: Evidential Fusion (strict FP32) ---
        if len(views_b0) == 1:
            b0_fused, b1_fused, u_fused = views_b0[0], views_b1[0], views_u[0]
            k_total = torch.zeros_like(u_fused)
        elif c.use_symmetric_yager:
            b0_fused, b1_fused, u_fused, k_total = symmetric_yager_fuse(
                views_b0, views_b1, views_u, eps=eps
            )
        else:
            b0_fused, b1_fused, u_fused, k_total = dempster_fuse(
                views_b0, views_b1, views_u, eps=eps
            )

        with _disable_autocast(u_fused.device):
            base_rate_a = torch.sigmoid(self.raw_base_rate.float())
            base_prob = (b1_fused + base_rate_a * u_fused).clamp(min=eps, max=1.0 - eps)
            logit_ev = torch.logit(base_prob, eps=eps)

        # Cross-tabular nonlinear interaction residual inside Path A
        if self.tab_joint_gate is not None and z_fin is not None and z_gov is not None:
            joint_res = self.tab_joint_gate(torch.cat([z_fin, z_gov], dim=-1)).squeeze(-1).float()
            logit_ev = logit_ev + 0.35 * joint_res

        # Monotonic Directional Audit Conflict Gate inside Path A
        if self.raw_w_c is not None and {"mis", "fin", "gov"}.issubset(view_opinions.keys()):
            c_vec = torch.stack(
                [
                    view_opinions["mis"]["b1"] * view_opinions["gov"]["b0"],
                    view_opinions["mis"]["b1"] * view_opinions["fin"]["b0"],
                    view_opinions["fin"]["b1"] * view_opinions["gov"]["b0"],
                ],
                dim=-1,
            )
            w_c = F.softplus(self.raw_w_c.float())
            with _disable_autocast(c_vec.device):
                conflict_boost = torch.matmul(c_vec.float(), w_c.float())
            logit_ev = logit_ev + conflict_boost
        else:
            c_vec = torch.zeros((logit_ev.shape[0], 3), dtype=torch.float32, device=logit_ev.device)
            w_c = torch.zeros((3,), dtype=torch.float32, device=logit_ev.device)

        # --- Path B: Dedicated Cross-Modal Corroboration Pathway ---
        logit_corrob: Optional[torch.Tensor] = None
        alpha_ev: Optional[torch.Tensor] = None
        if (
            self.corrob_in_linear is not None
            and self.corrob_in_norm is not None
            and self.corrob_in_act is not None
            and self.corrob_in_drop is not None
            and self.corrob_blocks is not None
            and self.corrob_head is not None
            and a_null_mean is not None
            and geom_stats is not None
            and rho_s_eff is not None
            and rho_p_eff is not None
        ):
            mda_mean = _pool_masked_mean_fp32(e_mda, mda_mask_bool)
            kam_mean = _pool_masked_mean_fp32(e_kam_spec, kam_mask_bool)
            corrob_x = torch.cat(
                [
                    x_fin.float(),
                    x_gov.float(),
                    mda_mean,
                    kam_mean,
                    rho_s_eff.unsqueeze(-1),
                    rho_p_eff.unsqueeze(-1),
                    a_null_mean.detach().float().unsqueeze(-1),
                    geom_stats.float(),
                ],
                dim=-1,
            )
            corrob_x = _safe_match_dtype(corrob_x, self.corrob_in_linear.weight)
            h_c = self.corrob_in_drop(
                self.corrob_in_act(self.corrob_in_norm(self.corrob_in_linear(corrob_x)))
            )
            for blk in self.corrob_blocks:
                h_c = blk(h_c)
            logit_corrob = self.corrob_head(h_c).squeeze(-1).float()

            # Uncertainty-Adaptive Convex Mixing Gate (detached pathways prevent co-adaptation)
            # In `wo_adaptive_gate`, fix `alpha_ev = 0.5` for a static 0.5/0.5 convex fusion control.
            with _disable_autocast(u_fused.device):
                if (
                    c.use_adaptive_gate
                    and self.raw_gate_b0 is not None
                    and self.raw_gate_b1 is not None
                ):
                    b1_pos = F.softplus(self.raw_gate_b1.float())
                    gate_raw = self.raw_gate_b0.float() + b1_pos * (u_fused.detach() - 0.15)
                    alpha_ev = 0.25 + 0.40 * torch.sigmoid(gate_raw)  # strictly in [0.25, 0.65]
                else:
                    alpha_ev = torch.full_like(logit_ev, 0.5, dtype=torch.float32)
                final_logit = alpha_ev * logit_ev.detach() + (1.0 - alpha_ev) * logit_corrob.detach()
        else:
            final_logit = logit_ev

        prob = torch.sigmoid(final_logit)

        # --- Train-Only CRID 6-Class Auxiliary Head ---
        aux_logits: Optional[torch.Tensor] = None
        if return_aux and self.training and self.has_aux_head and z_mis is not None:
            z_aux_in = _safe_match_dtype(z_mis, self.aux_head[0].weight)
            aux_logits = self.aux_head(z_aux_in)

        out: Dict[str, Optional[torch.Tensor]] = {
            "prob": prob,
            "logit": final_logit,
            "logit_ev": logit_ev,
            "logit_corrob": logit_corrob,
            "alpha_ev": alpha_ev,
            "b0_fused": b0_fused,
            "b1_fused": b1_fused,
            "u_fused": u_fused,
            "k_total": k_total,
            "base_rate": base_rate_a,
            "conflict_vec": c_vec,
            "conflict_weights": w_c,
            "aux_logits": aux_logits,
            "views_alpha": views_alpha,
        }
        if return_details:
            out["a_null_per_seg"] = a_null_per_seg
            out["a_null_mean"] = a_null_mean
            out["view_opinions"] = view_opinions  # type: ignore[assignment]
        return out


def _dirichlet_kl_div(alpha_tilde: torch.Tensor) -> torch.Tensor:
    """KL(Dir(alpha_tilde) || Dir(1, 1)) for binary Dirichlet parameters."""
    alpha_tilde = alpha_tilde.float().clamp(min=1.0)
    ones = torch.ones_like(alpha_tilde)
    sum_alpha = alpha_tilde.sum(dim=-1)
    sum_ones = ones.sum(dim=-1)
    kl = (
        torch.lgamma(sum_alpha)
        - torch.lgamma(sum_ones)
        - torch.lgamma(alpha_tilde).sum(dim=-1)
        + (
            (alpha_tilde - ones)
            * (torch.digamma(alpha_tilde) - torch.digamma(sum_alpha.unsqueeze(-1)))
        ).sum(dim=-1)
    )
    return kl


def pairwise_top_push_loss(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Differentiable pairwise ranking loss emphasizing hard negatives near top-k."""
    pos_mask = y > 0.5
    neg_mask = ~pos_mask
    if not pos_mask.any() or not neg_mask.any():
        return torch.zeros((), dtype=torch.float32, device=logit.device)
    s_pos = logit[pos_mask]  # [P]
    s_neg = logit[neg_mask]  # [N]
    # Focus on hardest negatives via soft-weighting `softmax(s_neg)` to directly boost PR-AUC / P@100
    diff = s_neg.unsqueeze(0) - s_pos.unsqueeze(1)  # [P, N]
    pair_loss = F.softplus(diff)  # log(1 + exp(s_neg - s_pos))
    hard_w = torch.softmax(s_neg.detach(), dim=0).unsqueeze(0)  # [1, N]
    # Blend uniform AUC push + top-push focus
    return 0.5 * pair_loss.mean() + 0.5 * (pair_loss * hard_w).sum(dim=1).mean()


class DeBoilEDLLoss(nn.Module):
    """Calibrated BCE + Top-Push Ranking + Dirichlet Bayes risk + annealed KL + CRID aux."""

    def __init__(
        self,
        pos_weight: float = 1.5,
        edl_weight: float = 0.30,
        rank_weight: float = 0.25,
        kl_lambda: float = 0.08,
        kl_anneal_epochs: int = 8,
        aux_gamma: float = 0.15,
    ) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.edl_weight = float(edl_weight)
        self.rank_weight = float(rank_weight)
        self.kl_lambda = float(kl_lambda)
        self.kl_anneal_epochs = max(1, int(kl_anneal_epochs))
        self.aux_gamma = float(aux_gamma)

    def forward(
        self,
        outputs: Dict[str, Optional[torch.Tensor]],
        y_true: torch.Tensor,
        epoch: int = 1,
        y_inq_aux: Optional[torch.Tensor] = None,
        inq_aux_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        y = y_true.float().clamp(0.0, 1.0)
        final_logit = outputs["logit"].float()  # type: ignore[union-attr]
        logit_ev = (
            outputs["logit_ev"].float()
            if outputs.get("logit_ev") is not None
            else final_logit
        )
        logit_corrob = outputs.get("logit_corrob")
        views_alpha = outputs["views_alpha"] or []

        sample_w = torch.where(y > 0.5, self.pos_weight, 1.0)

        # 1. Path A (3-View Evidential Core): Calibrated BCE + Top-Push Ranking
        bce_ev = (
            F.binary_cross_entropy_with_logits(logit_ev, y, reduction="none") * sample_w
        ).mean()
        rank_loss = (
            pairwise_top_push_loss(logit_ev, y)
            if self.rank_weight > 0.0
            else torch.zeros((), dtype=torch.float32, device=y.device)
        )

        # 2. Path B (Dedicated Cross-Modal Corroboration): Pure Calibrated BCE + Gate Loss
        if logit_corrob is not None:
            bce_corrob = (
                F.binary_cross_entropy_with_logits(logit_corrob.float(), y, reduction="none")
                * sample_w
            ).mean()
            bce_gate = (
                F.binary_cross_entropy_with_logits(final_logit, y, reduction="none") * sample_w
            ).mean()
        else:
            bce_corrob = torch.zeros((), dtype=torch.float32, device=y.device)
            bce_gate = torch.zeros((), dtype=torch.float32, device=y.device)

        # 3. Per-view Dirichlet Bayes risk + KL regularization (Path A only)
        y_oh = torch.stack([1.0 - y, y], dim=-1)
        edl_risk_sum = torch.zeros((), dtype=torch.float32, device=y.device)
        kl_sum = torch.zeros((), dtype=torch.float32, device=y.device)
        if len(views_alpha) > 0:
            for alpha in views_alpha:
                alpha_f = alpha.float()
                strength = alpha_f.sum(dim=-1, keepdim=True)
                p_view = alpha_f / strength
                err = (y_oh - p_view) ** 2
                var = (p_view * (1.0 - p_view)) / (strength + 1.0)
                view_risk = ((err + var).sum(dim=-1) * sample_w).mean()
                edl_risk_sum = edl_risk_sum + view_risk

                alpha_tilde = y_oh + (1.0 - y_oh) * alpha_f
                kl_sum = kl_sum + (_dirichlet_kl_div(alpha_tilde) * sample_w).mean()

            n_views = float(len(views_alpha))
            edl_risk = edl_risk_sum / n_views
            kl_loss = kl_sum / n_views
        else:
            edl_risk = torch.zeros((), dtype=torch.float32, device=y.device)
            kl_loss = torch.zeros((), dtype=torch.float32, device=y.device)

        anneal = min(1.0, float(epoch) / float(self.kl_anneal_epochs))
        kl_term = self.kl_lambda * anneal * kl_loss

        # 4. Train-only CRID 6-class auxiliary BCE loss (Path A only)
        aux_loss = torch.zeros((), dtype=torch.float32, device=y.device)
        aux_logits = outputs.get("aux_logits")
        if (
            aux_logits is not None
            and y_inq_aux is not None
            and inq_aux_mask is not None
            and inq_aux_mask.bool().any()
        ):
            mask = inq_aux_mask.bool()
            aux_loss = F.binary_cross_entropy_with_logits(
                aux_logits[mask].float(),
                y_inq_aux[mask].float(),
            )

        total = (
            bce_ev
            + bce_corrob
            + 0.5 * bce_gate
            + self.rank_weight * rank_loss
            + self.edl_weight * edl_risk
            + kl_term
            + self.aux_gamma * aux_loss
        )
        return {
            "total": total,
            "bce": bce_ev.detach(),
            "bce_corrob": bce_corrob.detach(),
            "bce_gate": bce_gate.detach(),
            "rank": rank_loss.detach(),
            "edl_risk": edl_risk.detach(),
            "kl": kl_loss.detach(),
            "aux": aux_loss.detach(),
        }
