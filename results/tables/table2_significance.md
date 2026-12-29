### Paired Statistical Significance Tests (DeBoil-EDL v3 vs. Baselines on 2023–2024 Test Set)

| Eval Mode | Baseline | Δ PR-AUC (95% CI) | Bootstrap p-value | Δ AUROC | DeLong z-stat | DeLong p-value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 5-Seed Ensemble | XGBoost | +0.0025 [-0.0110, +0.0166] | 0.7016 (n.s.) | -0.0038 | -0.783 | 0.4336 (n.s.) |
| 5-Seed Ensemble | Logistic | +0.0265 [+0.0122, +0.0413] | 0.0010 (***) | +0.0072 | +1.306 | 0.1917 (n.s.) |
| 5-Seed Ensemble | LightGBM | +0.0194 [+0.0035, +0.0343] | 0.0130 (*) | +0.0213 | +3.331 | 0.0009 (***) |
| Seed 42 | XGBoost | +0.0164 [-0.0049, +0.0266] | 0.1799 (n.s.) | +0.0147 | +2.217 | 0.0266 (*) |
| Seed 42 | Logistic | +0.0252 [+0.0114, +0.0397] | 0.0010 (***) | +0.0084 | +1.565 | 0.1175 (n.s.) |
| Seed 42 | LightGBM | +0.0366 [+0.0110, +0.0443] | 0.0040 (**) | +0.0430 | +5.542 | 0.0000 (***) |
