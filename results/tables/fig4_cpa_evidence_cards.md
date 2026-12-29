# Figure 4: CPA-Auditable Red-Flag Evidence Cards (Clean Opinion + Subsequent Restatement)

> Automatically screened from the 2023–2024 A-Share Out-of-Time Test Set (`clean_opinion == 1` & `subsequent_restatement == 1`).

## Case #1: Firm `002291` (Fiscal Year 2023)

| Signal | Value | Audit Interpretation |
| :--- | :---: | :--- |
| Predicted Restatement Risk ($\hat{p}$) | **0.3875** | Top-tier risk alert under Clean Unqualified Opinion |
| Fused Epistemic Uncertainty ($u^{\text{fused}}$) | **0.4531** | Senior CPA / EQCR triage priority |
| Directional Conflict $\mathbf{c} = [c_{m\to g}, c_{m\to f}, c_{f\to g}]$ | `[0.0697, 0.0771, 0.0882]` | L1 Norm = 0.2350 |
| Mean MD&A Null-Sink Escape ($\bar{a}_{\emptyset}$) | 0.6506 | Unaddressed management risk ratio (32 MD&A segs) |
| Mean KAM Boilerplate ($\bar{\rho}_{\text{self}} + \bar{\rho}_{\text{peer}}$) | 0.9543 | Non-idiosyncratic template share (3 KAM items) |

**Per-View Evidential Opinions ($b_1^{(v)}, u^{(v)}$)**: `mis`: ($b_1=0.211, u=0.329$), `fin`: ($b_1=0.268, u=0.364$), `gov`: ($b_1=0.287, u=0.385$)

### Top-3 Unaddressed MD&A Risk Segments (Highest Null-Sink Escape $a_{m,\emptyset}$)
- **Segment #19**: $a_{m,\emptyset} = 0.7335$
- **Segment #18**: $a_{m,\emptyset} = 0.7237$
- **Segment #3**: $a_{m,\emptyset} = 0.7218$

### KAM Boilerplate Decomposition ($\rho_{\text{self}} + \rho_{\text{peer}} + \|\mathbf{e}^{\text{spec}}\|_2^2 = 1$)
| KAM # | Title / Topic | $\rho_{\text{self}}$ | $\rho_{\text{peer}}$ | Total Boilerplate | Idiosyncratic Energy |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | 营业收入的确认 | 0.9619 | 0.0040 | 0.9660 | 0.0340 |
| 1 | 商誉减值事项 | 0.9565 | 0.0017 | 0.9582 | 0.0418 |
| 2 | 存货的存在及跌价准备的计提事项 | 0.9354 | 0.0033 | 0.9387 | 0.0613 |

### CSA 1504 / CSA 1521 Actionable CPA Workpaper Prompts
- [CSA 1504 §11-13] High MD&A-to-KAM Null-Sink escape rate: verify whether management-disclosed operational/impairment risks were substantively addressed in audit workpapers rather than omitted from Key Audit Matters.
- [CSA 1504 §A34-A40] Elevated KAM boilerplate ratio (self-rollover / peer-template): request entity-specific substantive testing evidence and sample-level audit trail.
- [CSA 1521 & CSA 1101] Governance/Opinion vs. Risk Conflict: clean opinion issued despite high financial or narrative red flags; escalate to EQCR partner for professional skepticism review.
- [CSA 1315] Narrative-Financial Divergence: cross-check MD&A risk disclosures against as-first-reported revenue-cashflow scissors, receivables, and goodwill.
- [Epistemic Triage] High fused epistemic uncertainty (u_fused): route engagement to Senior CPA manual inspection instead of automated clearance.

---

## Case #2: Firm `000820` (Fiscal Year 2024)

| Signal | Value | Audit Interpretation |
| :--- | :---: | :--- |
| Predicted Restatement Risk ($\hat{p}$) | **0.3781** | Top-tier risk alert under Clean Unqualified Opinion |
| Fused Epistemic Uncertainty ($u^{\text{fused}}$) | **0.4557** | Senior CPA / EQCR triage priority |
| Directional Conflict $\mathbf{c} = [c_{m\to g}, c_{m\to f}, c_{f\to g}]$ | `[0.1572, 0.1076, 0.1401]` | L1 Norm = 0.4050 |
| Mean MD&A Null-Sink Escape ($\bar{a}_{\emptyset}$) | 0.5475 | Unaddressed management risk ratio (32 MD&A segs) |
| Mean KAM Boilerplate ($\bar{\rho}_{\text{self}} + \bar{\rho}_{\text{peer}}$) | 0.6857 | Non-idiosyncratic template share (3 KAM items) |

**Per-View Evidential Opinions ($b_1^{(v)}, u^{(v)}$)**: `mis`: ($b_1=0.308, u=0.346$), `fin`: ($b_1=0.275, u=0.370$), `gov`: ($b_1=0.151, u=0.341$)

### Top-3 Unaddressed MD&A Risk Segments (Highest Null-Sink Escape $a_{m,\emptyset}$)
- **Segment #17**: $a_{m,\emptyset} = 0.6735$
- **Segment #19**: $a_{m,\emptyset} = 0.6457$
- **Segment #12**: $a_{m,\emptyset} = 0.6293$

### KAM Boilerplate Decomposition ($\rho_{\text{self}} + \rho_{\text{peer}} + \|\mathbf{e}^{\text{spec}}\|_2^2 = 1$)
| KAM # | Title / Topic | $\rho_{\text{self}}$ | $\rho_{\text{peer}}$ | Total Boilerplate | Idiosyncratic Energy |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | 商誉减值 | 0.8307 | 0.0307 | 0.8614 | 0.1386 |
| 1 | 应收账款减值 | 0.0000 | 0.5820 | 0.5820 | 0.4180 |
| 2 | 收入确认 | 0.5676 | 0.0461 | 0.6137 | 0.3863 |

### CSA 1504 / CSA 1521 Actionable CPA Workpaper Prompts
- [CSA 1504 §11-13] High MD&A-to-KAM Null-Sink escape rate: verify whether management-disclosed operational/impairment risks were substantively addressed in audit workpapers rather than omitted from Key Audit Matters.
- [CSA 1504 §A34-A40] Elevated KAM boilerplate ratio (self-rollover / peer-template): request entity-specific substantive testing evidence and sample-level audit trail.
- [CSA 1521 & CSA 1101] Governance/Opinion vs. Risk Conflict: clean opinion issued despite high financial or narrative red flags; escalate to EQCR partner for professional skepticism review.
- [CSA 1315] Narrative-Financial Divergence: cross-check MD&A risk disclosures against as-first-reported revenue-cashflow scissors, receivables, and goodwill.
- [Epistemic Triage] High fused epistemic uncertainty (u_fused): route engagement to Senior CPA manual inspection instead of automated clearance.

---

## Case #3: Firm `300081` (Fiscal Year 2023)

| Signal | Value | Audit Interpretation |
| :--- | :---: | :--- |
| Predicted Restatement Risk ($\hat{p}$) | **0.3490** | Top-tier risk alert under Clean Unqualified Opinion |
| Fused Epistemic Uncertainty ($u^{\text{fused}}$) | **0.4528** | Senior CPA / EQCR triage priority |
| Directional Conflict $\mathbf{c} = [c_{m\to g}, c_{m\to f}, c_{f\to g}]$ | `[0.0481, 0.0503, 0.0937]` | L1 Norm = 0.1921 |
| Mean MD&A Null-Sink Escape ($\bar{a}_{\emptyset}$) | 0.6437 | Unaddressed management risk ratio (32 MD&A segs) |
| Mean KAM Boilerplate ($\bar{\rho}_{\text{self}} + \bar{\rho}_{\text{peer}}$) | 0.9559 | Non-idiosyncratic template share (2 KAM items) |

**Per-View Evidential Opinions ($b_1^{(v)}, u^{(v)}$)**: `mis`: ($b_1=0.139, u=0.327$), `fin`: ($b_1=0.284, u=0.371$), `gov`: ($b_1=0.283, u=0.385$)

### Top-3 Unaddressed MD&A Risk Segments (Highest Null-Sink Escape $a_{m,\emptyset}$)
- **Segment #19**: $a_{m,\emptyset} = 0.7399$
- **Segment #10**: $a_{m,\emptyset} = 0.7297$
- **Segment #0**: $a_{m,\emptyset} = 0.7191$

### KAM Boilerplate Decomposition ($\rho_{\text{self}} + \rho_{\text{peer}} + \|\mathbf{e}^{\text{spec}}\|_2^2 = 1$)
| KAM # | Title / Topic | $\rho_{\text{self}}$ | $\rho_{\text{peer}}$ | Total Boilerplate | Idiosyncratic Energy |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | 存货跌价准备 | 0.9503 | 0.0021 | 0.9524 | 0.0476 |
| 1 | 收入确认 | 0.9579 | 0.0015 | 0.9594 | 0.0406 |

### CSA 1504 / CSA 1521 Actionable CPA Workpaper Prompts
- [CSA 1504 §11-13] High MD&A-to-KAM Null-Sink escape rate: verify whether management-disclosed operational/impairment risks were substantively addressed in audit workpapers rather than omitted from Key Audit Matters.
- [CSA 1504 §A34-A40] Elevated KAM boilerplate ratio (self-rollover / peer-template): request entity-specific substantive testing evidence and sample-level audit trail.
- [CSA 1521 & CSA 1101] Governance/Opinion vs. Risk Conflict: clean opinion issued despite high financial or narrative red flags; escalate to EQCR partner for professional skepticism review.
- [CSA 1315] Narrative-Financial Divergence: cross-check MD&A risk disclosures against as-first-reported revenue-cashflow scissors, receivables, and goodwill.
- [Epistemic Triage] High fused epistemic uncertainty (u_fused): route engagement to Senior CPA manual inspection instead of automated clearance.

---
