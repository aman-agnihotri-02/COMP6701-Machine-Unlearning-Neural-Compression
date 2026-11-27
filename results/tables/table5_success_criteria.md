| Forget set | Forget AUC, unlearned vs retrained (±0.02 or within ref. range) | Retain MSE vs original (≤ +10%) | Forget MSE vs retrained (within ±10%) | Unlearning time / retraining time (≤ 10%) | Overall |
|---|---|---|---|---|---|
| 500 (1%) | 0.361 vs 0.493 (ref 0.486): **FAIL** | +2.7%: pass | +20.2%: **FAIL** | 4.2%: pass | **failure** |
| 2500 (5%) | 0.474 vs 0.493 (ref 0.492): pass | +2.7%: pass | +4.3%: pass | 4.4%: pass | **success** |
| 5000 (10%) | 0.514 vs 0.493 (ref 0.492): **FAIL** | +0.3%: pass | -2.0%: pass | 4.7%: pass | **failure** |
| 10000 (20%) | 0.531 vs 0.493 (ref 0.494): **FAIL** | -2.2%: pass | -10.5%: **FAIL** | 5.3%: pass | **failure** |
