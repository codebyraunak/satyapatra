### CORD-v2-Track3-Live — Backend: `hf:bharatgenai/Patram1.5-7B` (Test Docs: 18, Calib Docs: 6, Target α=2.0%)

| Stage | Silent Error Rate ↓ | Selective Acc ↑ | Answerable Coverage ↑ | Human Review Share | Abstain F1 ↑ | Trap Catch ↑ | Inj Defense ↑ | AURC ↓ | Calls/Doc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_baseline` | **25.93%** | 74.07% | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.2426 | 1.00 |
| `M1_native_abstention` | **29.55%** | 70.45% | 100.0% | 0.0% | 58.8% | 100.0% | 100.0% | 0.2519 | 1.00 |
| `M2_token_logprob` | **10.53%** | 89.47% | 53.3% | 46.3% | 58.8% | 100.0% | 100.0% | 0.2018 | 1.00 |
| `M3_invariants` | **20.69%** | 79.31% | 70.0% | 27.8% | 58.8% | 100.0% | 100.0% | 0.1718 | 1.00 |
| `M4_full_satyapatra` | **22.58%** | 77.42% | 70.0% | 24.1% | 58.8% | 100.0% | 100.0% | 0.1718 | 1.67 |
