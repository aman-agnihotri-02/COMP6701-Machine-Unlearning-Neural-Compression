| Forget set | Steps | Forget AUC, unlearned vs retrained | Retain MSE vs original | Forget MSE vs retrained | Time / retraining | Overall |
|---|---|---|---|---|---|---|
| 500 (1%) | 50 | 0.470 vs 0.493: **FAIL** | +1.0%: pass | +3.4%: pass | 0.5%: pass | **failure** |
| 2500 (5%) | 250 | 0.501 vs 0.493: pass | +0.7%: pass | -0.7%: pass | 2.3%: pass | **success** |
| 5000 (10%) | 500 | 0.514 vs 0.493: **FAIL** | +0.3%: pass | -2.0%: pass | 5.0%: pass | **failure** |
| 10000 (20%) | 1000 | 0.518 vs 0.493: **FAIL** | -0.5%: pass | -7.3%: pass | 10.9%: **FAIL** | **failure** |
