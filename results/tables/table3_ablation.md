### Table 3: Component Ablation Study (Seed=42, A-Share Test Set 2023–2024)

| Variant | PR-AUC | AUROC | R@5% | R@10% | P@100 | NDCG@100 | F1 | ECE | CS@10:1 (%) | Δ PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeBoil-EDL (Full)** | 0.2226 | 0.7259 | 0.1868 | 0.2926 | 0.4900 | 0.5268 | 0.2630 | 0.0089 | 20.92 | — |
| w/o Null-Sink Attention | 0.2200 | 0.7225 | 0.1857 | 0.2914 | 0.4800 | 0.5164 | 0.2637 | 0.0110 | 20.79 | -0.0027 |
| w/o Symmetric Yager (Dempster) | 0.2218 | 0.7257 | 0.1892 | 0.2891 | 0.4700 | 0.5157 | **0.2690** | 0.0085 | 20.53 | -0.0008 |
| w/o Directional Conflict Gate | **0.2242** | **0.7267** | 0.1904 | **0.2949** | **0.5100** | **0.5451** | 0.2677 | 0.0075 | **21.17** | +0.0015 |
| w/o CRID Aux Head | 0.2214 | 0.7181 | **0.1927** | 0.2891 | 0.5000 | 0.5080 | 0.2608 | 0.0100 | 20.53 | -0.0012 |
| Text-Only View | 0.1196 | 0.5869 | 0.1069 | 0.1798 | 0.2000 | 0.2047 | 0.1607 | 0.0166 | 8.66 | -0.1030 |
| Tabular-Only Views | 0.2214 | 0.7241 | 0.1833 | 0.2844 | 0.4900 | 0.4736 | 0.2653 | **0.0056** | 20.02 | -0.0012 |
| w/o Self-Boilerplate Decouple | 0.2225 | 0.7264 | 0.1821 | **0.2949** | 0.4900 | 0.5252 | 0.2622 | 0.0090 | **21.17** | -0.0002 |
| w/o Peer-Boilerplate Decouple | 0.2225 | 0.7260 | 0.1868 | 0.2938 | 0.4900 | 0.5263 | 0.2627 | 0.0088 | 21.04 | -0.0001 |
| w/o EB Shrinkage* | 0.2226 | 0.7259 | 0.1868 | 0.2926 | 0.4900 | 0.5268 | 0.2630 | 0.0089 | 20.92 | +0.0000 |
| w/o Mean-Centering* | 0.2226 | 0.7259 | 0.1868 | 0.2926 | 0.4900 | 0.5268 | 0.2630 | 0.0089 | 20.92 | +0.0000 |

_Notes: `*` denotes offline preprocessing ablations (`wo_eb_shrinkage`, `wo_mean_centering`) evaluated on the shared pre-decoupled bundle; dedicated unshrunk/uncentered embedding bundles are required to isolate preprocessing-stage deltas._
