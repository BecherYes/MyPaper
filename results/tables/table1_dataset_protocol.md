### Table 1: Dataset Statistics & Point-in-Time (`May 1`) Screening Protocol

#### Panel A: Out-of-Time Partitioning & Zero Look-Ahead Label Masking

| Partition | Fiscal Years | Feature Cutoff | Label Mask Cutoff ($T_{\text{mask}}$) | Firm-Years ($N$) | Ever Misstated | Visible Positives ($N_+$, Rate) | Masked Future Positives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Prior Template Base | 2017 | 2018-04-30 | N/A (Prior Only) | 3,559 | 601 (16.89%) | — | — |
| Train | 2018–2021 | 2022-04-30 | 2023-04-30 | 16,424 | 2,642 (16.09%) | 1,942 (11.82%) | 700 |
| Validation | 2022 | 2023-04-30 | 2024-04-30 | 4,909 | 596 (12.14%) | 370 (7.54%) | 226 |
| Test (Out-of-Time) | 2023–2024 | 2025-04-30 | 2026-12-15 | 10,421 | 855 (8.20%) | 851 (8.17%) | 4 |
| **Total Corpus (2017–2024)** | 2017–2024 | 2025-04-30 | Point-in-Time | 35,313 | 4,694 (13.29%) | 3,163 (9.96%) | 930 |

#### Panel B: As-First-Reported Financial Filtering & Multi-Modal Text Corpus Summary

- **As-First-Reported Financial Statements (CSMAR + CNINFO Patch)**: Balance Sheet dropped `3,544` restated rows & restored `2,857` original filings (`42,246` firm-years); Income Statement dropped `3,405` restated rows & restored `2,692` (`42,385`); Cash Flow dropped `812` restated rows & restored `599` (`44,977`).
- **Encoded Narrative Corpus (`BAAI/bge-m3`, FP16)**: `1,093,778` MD&A risk/operations segments (`30.97` segs/firm-year, $L_m \le 32$) and `67,869` standardized KAM items (`1.92` KAMs/firm-year, $0 \le L_k \le 6$).
- **Train-Only `CRID` 6-Class Inquiry Aux Labels (2018–2021 strictly)**: `inq_revenue`=1,925, `inq_impairment`=1,560, `inq_cash_rp`=1,698, `inq_inv_cost`=1,410, `inq_expense`=996, `inq_solvency`=1,351.
