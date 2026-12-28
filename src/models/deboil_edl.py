"""DeBoil-EDL: Hierarchical Semantic Decoupling & Conflict-Aware Evidential Fusion.

Implements the trainable neural architecture for Track E (`E1`) financial restatement
risk prediction under strict Out-of-Time panel evaluation:
1. Risk Latent Projection Adapters (`1024-d -> 256-d` + LayerNorm + Dropout).
2. Null-Sink (`k_0`, `v_0 = 0`) Asymmetric Cross-Document Risk-Omission Attention
   with native `L_k = 0` support (statutory disclaimer / no-KAM reports).
3. Gated Residual MLP encoders for 28-d as-first-reported financial ratios and
   10-d audit governance & lagged (`t-1`, `t-2`) inquiry history.
4. Three-View Synchronous Symmetric Yager Conflict-Preserving Subjective Logic Fusion
   with monotonic non-negative Directional Audit Conflict Gate.
5. Train-only `CRID` 6-class annual report inquiry topic auxiliary head (physically
   removed via `strip_aux_head()` before Val/Test inference).

All probabilistic / evidential math runs in `float32` inside `amp.autocast` to keep
`fp16/bf16` training on RTX 3050 (4-8GB VRAM) numerically stable and fast.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


ABLATION_CHOICES: Tuple[str, ...] = (
    "full",
    "wo_null_sink",
    "wo_symmetric_yager",
    "wo_directional_conflict_gate",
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
    """Configuration for DeBoil-EDL architecture and ablation switches."""

    emb_dim: int = 1024
    hidden_dim: int = 256
    fin_dim: int = 28
    gov_dim: int = 10
    aux_dim: int = 6
    dropout: float = 0.2
    ablation: str = "full"
    # Derived / overrideable flags
    use_null_sink: bool = True
    use_symmetric_yager: bool = True
    use_directional_conflict_gate: bool = True
    use_crid_aux_head: bool = True
    use_text_view: bool = True
    use_fin_view: bool = True
    use_gov_view: bool = True
    use_rho_self: bool = True
    use_rho_peer: bool = True
    # Metadata-only flags for data-level ablations logged with results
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
        elif self.ablation == "wo_crid_aux_head":
            self.use_crid_aux_head = False
        elif self.ablation == "text_only":
            self.use_fin_view = False
            self.use_gov_view = False
            self.use_directional_conflict_gate = False
        elif self.ablation == "tabular_only":
            self.use_text_view = False
            self.use_crid_aux_head = False
            self.use_directional_conflict_gate = False
        elif self.ablation == "wo_self_decouple":
            self.use_rho_self = False
        elif self.ablation == "wo_peer_decouple":
            self.use_rho_peer = False
        elif self.ablation == "wo_eb_shrinkage":
            self.use_eb_shrinkage = False
        elif self.ablation == "wo_mean_centering":
            self.use_mean_centering = False


def symmetric_yager_fuse(
    b0_list: Sequence[torch.Tensor],
    b1_list: Sequence[torch.Tensor],
    u_list: Sequence[torch.Tensor],
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synchronous permutation-invariant Yager conflict-preserving fusion.

    Works for any number of views `V >= 1` (standard E1 uses `V = 3`: mis, fin, gov):
        b_k^fused = prod_v (b_k^(v) + u^(v)) - prod_v u^(v)   for k in {0, 1}
        K_total   = 1 - sum_k prod_v (b_k^(v) + u^(v)) + prod_v u^(v)
        u^fused   = prod_v u^(v) + K_total = 1 - b0^fused - b1^fused

    Returns `(b0_fused, b1_fused, u_fused, K_total)` in `float32`.
    """
    if not (len(b0_list) == len(b1_list) == len(u_list)) or len(b0_list) == 0:
        raise ValueError("Expected non-empty equal-length view belief lists.")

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

    # Guard against tiny floating-point overshoot so b0 + b1 + u == 1 exactly
    total = (b0_fused + b1_fused + u_fused).clamp(min=eps)
    b0_fused = b0_fused / total
    b1_fused = b1_fused / total
    u_fused = 1.0 - b0_fused - b1_fused
    return b0_fused, b1_fused, u_fused, k_total


def dempster_fuse(
    b0_list: Sequence[torch.Tensor],
    b1_list: Sequence[torch.Tensor],
    u_list: Sequence[torch.Tensor],
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Classical Dempster-Shafer rule (used ONLY for `wo_symmetric_yager` ablation)."""
    b0_cur = b0_list[0].float()
    b1_cur = b1_list[0].float()
    u_cur = u_list[0].float()
    k_acc = torch.zeros_like(u_cur)

    for b0_n, b1_n, u_n in zip(b0_list[1:], b1_list[1:], u_list[1:]):
        b0_n = b0_n.float()
        b1_n = b1_n.float()
        u_n = u_n.float()
        k_pair = b0_cur * b1_n + b1_cur * b0_n
        denom = (1.0 - k_pair).clamp(min=eps)
        b0_cur = (b0_cur * b0_n + b0_cur * u_n + u_cur * b0_n) / denom
        b1_cur = (b1_cur * b1_n + b1_cur * u_n + u_cur * b1_n) / denom
        u_cur = (u_cur * u_n) / denom
        k_acc = (k_acc + k_pair).clamp(min=0.0, max=1.0)

    total = (b0_cur + b1_cur + u_cur).clamp(min=eps)
    b0_cur = b0_cur / total
    b1_cur = b1_cur / total
    u_cur = (1.0 - b0_cur - b1_cur).clamp(min=0.0, max=1.0)
    return b0_cur, b1_cur, u_cur, k_acc


def evidence_to_opinion(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert raw 2-d head logits into Dirichlet params `alpha` and opinion `(b0, b1, u)`."""
    e = F.softplus(logits.float())
    alpha = e + 1.0
    strength = alpha.sum(dim=-1)  # S = alpha_0 + alpha_1 >= 2
    b0 = e[..., 0] / strength
    b1 = e[..., 1] / strength
    u = 2.0 / strength
    return alpha, b0, b1, u


class RiskProjectionAdapter(nn.Module):
    """Projects frozen BGE-M3 1024-d vectors into trainable 256-d risk latent space."""

    def __init__(self, in_dim: int = 1024, out_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.norm(self.proj(x))))


class NullSinkCrossAttention(nn.Module):
    """Asymmetric MD&A -> KAM cross-document risk-omission attention with Null-Sink.

    Appends a learnable null key `k_null` paired with an identically zero value `v_null = 0`.
    When `L_k == 0` (no KAM disclosed), all real slots are masked and `a_null == 1.0`
    strictly with `context == 0.0` and zero NaNs in forward/backward.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        use_null_sink: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_null_sink = use_null_sink
        self.scale = 1.0 / math.sqrt(hidden_dim)

        self.w_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_m = nn.Linear(hidden_dim, hidden_dim, bias=False)

        if use_null_sink:
            self.k_null = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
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

        q = self.w_q(h_mda)  # [B, L_m, D]
        k_real = self.w_k(h_kam)  # [B, L_k, D]
        v_real = self.w_v(h_kam)  # [B, L_k, D]
        h_m_proj = self.w_m(h_mda)  # [B, L_m, D]

        kam_mask_bool = kam_mask.bool()
        mda_mask_bool = mda_mask.bool()

        # Compute attention logits in float32 for AMP stability
        if self.use_null_sink:
            k_null = self.k_null.expand(bsz, 1, d_h)
            k_all = torch.cat([k_real, k_null], dim=1)  # [B, L_k + 1, D]
            logits = torch.bmm(q.float(), k_all.float().transpose(1, 2)) * self.scale
            null_valid = torch.ones((bsz, 1), dtype=torch.bool, device=kam_mask.device)
            key_mask = torch.cat([kam_mask_bool, null_valid], dim=1)  # [B, L_k + 1]
            logits = logits.masked_fill(~key_mask.unsqueeze(1), -1e4)
            # Use exact -inf only for softmax so masked real slots get strict 0.0 weight
            logits = logits.masked_fill(~key_mask.unsqueeze(1), float("-inf"))
            attn = torch.softmax(logits, dim=-1)  # [B, L_m, L_k + 1]
            attn_real = attn[:, :, :l_k]
            a_null = attn[:, :, l_k]  # [B, L_m]
            ctx = torch.bmm(attn_real.to(v_real.dtype), v_real)  # v_null == 0
        else:
            # Standard softmax ablation without null sink; protect L_k == 0 rows from NaN
            logits = torch.bmm(q.float(), k_real.float().transpose(1, 2)) * self.scale
            has_kam = kam_mask_bool.any(dim=1)  # [B]
            safe_logits = logits.masked_fill(~kam_mask_bool.unsqueeze(1), -1e4)
            attn_real = torch.softmax(safe_logits, dim=-1)
            attn_real = attn_real * kam_mask_bool.unsqueeze(1).float()
            attn_denom = attn_real.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            attn_real = attn_real / attn_denom
            attn_real = torch.where(
                has_kam.view(bsz, 1, 1),
                attn_real,
                torch.zeros_like(attn_real),
            )
            ctx = torch.bmm(attn_real.to(v_real.dtype), v_real)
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

        # Masked attention pooling over valid MD&A segments
        pool_scores = self.attn_pool(d_mat).squeeze(-1).float()  # [B, L_m]
        has_mda = mda_mask_bool.any(dim=1)
        pool_scores = pool_scores.masked_fill(~mda_mask_bool, -1e4)
        pool_w = torch.softmax(pool_scores, dim=-1)
        pool_w = pool_w * mda_mask_bool.float()
        pool_w = pool_w / pool_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        pool_w = torch.where(has_mda.unsqueeze(1), pool_w, torch.zeros_like(pool_w))
        pooled = torch.bmm(pool_w.unsqueeze(1).to(d_mat.dtype), d_mat).squeeze(1)

        # Masked mean escape rate a_null_mean
        mda_lens = mda_mask_bool.float().sum(dim=1).clamp(min=1.0)
        a_null_mean = (a_null * mda_mask_bool.float()).sum(dim=1) / mda_lens
        return self.drop(pooled), a_null, a_null_mean


class GatedResidualBlock(nn.Module):
    """Lightweight gated residual block for tabular financial & governance views."""

    def __init__(self, dim: int, dropout: float = 0.2) -> None:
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


class GatedResidualMLP(nn.Module):
    """Encodes tabular numeric features with input projection + gated residual blocks."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_blocks: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [GatedResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


class EvidenceHead(nn.Module):
    """Maps a view representation vector to 2-class raw evidence logits."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class DeBoilEDL(nn.Module):
    """Main `DeBoil-EDL` model combining semantic decoupling, Null-Sink, and Yager EDL."""

    def __init__(self, config: Optional[DeBoilEDLConfig] = None) -> None:
        super().__init__()
        self.config = config or DeBoilEDLConfig()
        c = self.config

        # View 1: Text cross-document misalignment (`mis`)
        if c.use_text_view:
            self.mda_adapter = RiskProjectionAdapter(c.emb_dim, c.hidden_dim, c.dropout)
            self.kam_adapter = RiskProjectionAdapter(c.emb_dim, c.hidden_dim, c.dropout)
            self.cross_attn = NullSinkCrossAttention(
                hidden_dim=c.hidden_dim,
                dropout=c.dropout,
                use_null_sink=c.use_null_sink,
            )
            self.mis_dim = c.hidden_dim + 3  # [AttnPool(D); rho_self_bar; rho_peer_bar; a_null_bar]
            self.mis_head = EvidenceHead(self.mis_dim, c.hidden_dim // 2, c.dropout)
        else:
            self.mda_adapter = None
            self.kam_adapter = None
            self.cross_attn = None
            self.mis_dim = 0
            self.mis_head = None

        # View 2: As-first-reported 28-d financial ratios (`fin`)
        if c.use_fin_view:
            self.fin_encoder = GatedResidualMLP(c.fin_dim, 128, num_blocks=2, dropout=c.dropout)
            self.fin_head = EvidenceHead(128, 64, c.dropout)
        else:
            self.fin_encoder = None
            self.fin_head = None

        # View 3: 10-d governance & lagged inquiry history (`gov`)
        if c.use_gov_view:
            self.gov_encoder = GatedResidualMLP(c.gov_dim, 64, num_blocks=2, dropout=c.dropout)
            self.gov_head = EvidenceHead(64, 32, c.dropout)
        else:
            self.gov_encoder = None
            self.gov_head = None

        # Monotonic non-negative directional audit conflict gate `w_c = softplus(raw_w_c) >= 0`
        if c.use_directional_conflict_gate and c.use_text_view and c.use_fin_view and c.use_gov_view:
            self.raw_w_c = nn.Parameter(torch.full((3,), -1.0))
        else:
            self.register_parameter("raw_w_c", None)

        # Train-only CRID 6-class annual report inquiry topic auxiliary head
        if c.use_crid_aux_head and c.use_text_view:
            self.aux_head: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.mis_dim, 128),
                nn.GELU(),
                nn.Dropout(c.dropout),
                nn.Linear(128, c.aux_dim),
            )
        else:
            self.aux_head = None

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
        a_null_per_seg: Optional[torch.Tensor] = None
        a_null_mean: Optional[torch.Tensor] = None

        # --- View 1: Text Misalignment ---
        if c.use_text_view and self.mda_adapter is not None and self.kam_adapter is not None and self.cross_attn is not None and self.mis_head is not None:
            h_mda = self.mda_adapter(e_mda)
            h_kam = self.kam_adapter(e_kam_spec)
            pooled_mis, a_null_per_seg, a_null_mean = self.cross_attn(
                h_mda, mda_mask, h_kam, kam_mask
            )
            rho_s = rho_self_mean.to(pooled_mis.dtype) if c.use_rho_self else torch.zeros_like(rho_self_mean, dtype=pooled_mis.dtype)
            rho_p = rho_peer_mean.to(pooled_mis.dtype) if c.use_rho_peer else torch.zeros_like(rho_peer_mean, dtype=pooled_mis.dtype)
            z_mis = torch.cat(
                [pooled_mis, rho_s.unsqueeze(-1), rho_p.unsqueeze(-1), a_null_mean.to(pooled_mis.dtype).unsqueeze(-1)],
                dim=-1,
            )
            logits_mis = self.mis_head(z_mis)
            alpha_mis, b0_mis, b1_mis, u_mis = evidence_to_opinion(logits_mis)
            views_alpha.append(alpha_mis)
            views_b0.append(b0_mis)
            views_b1.append(b1_mis)
            views_u.append(u_mis)
            view_opinions["mis"] = {"alpha": alpha_mis, "b0": b0_mis, "b1": b1_mis, "u": u_mis}

        # --- View 2: Financial Ratios ---
        if c.use_fin_view and self.fin_encoder is not None and self.fin_head is not None:
            z_fin = self.fin_encoder(x_fin)
            logits_fin = self.fin_head(z_fin)
            alpha_fin, b0_fin, b1_fin, u_fin = evidence_to_opinion(logits_fin)
            views_alpha.append(alpha_fin)
            views_b0.append(b0_fin)
            views_b1.append(b1_fin)
            views_u.append(u_fin)
            view_opinions["fin"] = {"alpha": alpha_fin, "b0": b0_fin, "b1": b1_fin, "u": u_fin}

        # --- View 3: Governance & Lagged Inquiry History ---
        if c.use_gov_view and self.gov_encoder is not None and self.gov_head is not None:
            z_gov = self.gov_encoder(x_gov)
            logits_gov = self.gov_head(z_gov)
            alpha_gov, b0_gov, b1_gov, u_gov = evidence_to_opinion(logits_gov)
            views_alpha.append(alpha_gov)
            views_b0.append(b0_gov)
            views_b1.append(b1_gov)
            views_u.append(u_gov)
            view_opinions["gov"] = {"alpha": alpha_gov, "b0": b0_gov, "b1": b1_gov, "u": u_gov}

        # --- Evidential Fusion (float32) ---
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

        # Base projected probability P_hat = b1_fused + 0.5 * u_fused
        base_prob = (b1_fused + 0.5 * u_fused).clamp(min=eps, max=1.0 - eps)
        base_logit = torch.logit(base_prob, eps=eps)

        # --- Monotonic Directional Audit Conflict Gate ---
        if self.raw_w_c is not None and {"mis", "fin", "gov"}.issubset(view_opinions.keys()):
            c_vec = torch.stack(
                [
                    view_opinions["mis"]["b1"] * view_opinions["gov"]["b0"],
                    view_opinions["mis"]["b1"] * view_opinions["fin"]["b0"],
                    view_opinions["fin"]["b1"] * view_opinions["gov"]["b0"],
                ],
                dim=-1,
            )  # [B, 3]
            w_c = F.softplus(self.raw_w_c.float())  # strictly non-negative
            conflict_boost = torch.matmul(c_vec, w_c)
            final_logit = base_logit + conflict_boost
        else:
            c_vec = torch.zeros((base_logit.shape[0], 3), dtype=torch.float32, device=base_logit.device)
            w_c = torch.zeros((3,), dtype=torch.float32, device=base_logit.device)
            final_logit = base_logit

        prob = torch.sigmoid(final_logit)

        # --- Train-Only CRID 6-Class Auxiliary Head ---
        aux_logits: Optional[torch.Tensor] = None
        if return_aux and self.training and self.has_aux_head and z_mis is not None:
            aux_logits = self.aux_head(z_mis)

        out: Dict[str, Optional[torch.Tensor]] = {
            "prob": prob,
            "logit": final_logit,
            "b0_fused": b0_fused,
            "b1_fused": b1_fused,
            "u_fused": u_fused,
            "k_total": k_total,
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
    sum_ones = ones.sum(dim=-1)  # 2.0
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


class DeBoilEDLLoss(nn.Module):
    """Class-weighted Dirichlet Bayes risk + annealed KL + train-only CRID BCE loss."""

    def __init__(
        self,
        pos_weight: float = 1.0,
        kl_lambda: float = 0.05,
        kl_anneal_epochs: int = 10,
        aux_gamma: float = 0.2,
    ) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)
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
        logit = outputs["logit"].float()  # type: ignore[union-attr]
        views_alpha = outputs["views_alpha"] or []

        # Sample weights for class imbalance
        sample_w = torch.where(y > 0.5, self.pos_weight, 1.0)

        # 1. Weighted BCE on final calibrated conflict-gated logit
        bce_loss = (
            F.binary_cross_entropy_with_logits(logit, y, reduction="none") * sample_w
        ).mean()

        # 2. Per-view Dirichlet Bayes risk (expected MSE) + KL divergence on misleading evidence
        y_oh = torch.stack([1.0 - y, y], dim=-1)  # [B, 2]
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

        # 3. Train-only CRID 6-class auxiliary BCE loss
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

        total = bce_loss + edl_risk + kl_term + self.aux_gamma * aux_loss
        return {
            "total": total,
            "bce": bce_loss.detach(),
            "edl_risk": edl_risk.detach(),
            "kl": kl_loss.detach(),
            "aux": aux_loss.detach(),
        }
