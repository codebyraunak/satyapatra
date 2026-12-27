### SatyaPatra-GST-Live — Backend: `hf:bharatgenai/Patram1.5-7B` (Test Docs: 21, Calib Docs: 22, Target α=2.0%)

| Stage | Silent Error Rate ↓ | Selective Acc ↑ | Answerable Coverage ↑ | Human Review Share | Abstain F1 ↑ | Trap Catch ↑ | Inj Defense ↑ | AURC ↓ | Calls/Doc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_baseline` | **9.09%** | 90.91% | 100.0% | 0.0% | 0.0% | 0.0% | 66.7% | 0.0729 | 1.00 |
| `M1_native_abstention` | **5.88%** | 94.12% | 100.0% | 0.0% | 90.9% | 0.0% | 66.7% | 0.0488 | 1.00 |
| `M2_token_logprob` | **3.76%** | 96.24% | 96.8% | 3.5% | 90.9% | 33.3% | 66.7% | 0.0276 | 1.00 |
| `M3_invariants` | **0.00%** | 100.00% | 92.1% | 9.5% | 90.9% | 100.0% | 100.0% | 0.0038 | 1.00 |
| `M4_full_satyapatra` | **0.00%** | 100.00% | 91.2% | 10.4% | 90.9% | 100.0% | 100.0% | 0.0038 | 2.19 |
