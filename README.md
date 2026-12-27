# SatyaPatra

Calibrated verification and abstention layer for **BharatGen Patram 1.5 (`bharatgenai/Patram1.5-7B`)** built for Track 3 (*Zero Silent Errors*) of the Patram Innovision Hackathon 2026.

SatyaPatra wraps Patram 1.5 (which handles all document reading) in a multi-signal verification pipeline and returns every extracted field with one of three routing decisions:
- `AUTO_ACCEPT` — verified, low risk, safe for downstream automation
- `ESCALATE_REVIEW` — uncertain, invariant violation, view disagreement, or adversarial input flagged for human review
- `ABSTAIN_UNANSWERABLE` — missing or unreadable field; abstained rather than guessed

## Pipeline Overview

```text
Document Image
  -> Layer 0: Image Quality Gate & Auto-Remediation (blur, skew, lighting, deskew, CLAHE)
  -> Layer 1: Patram 1.5 OCR 3.0 Extraction + Per-Field Token Log-Probs & Entropy
  -> Layer 2: Deterministic Financial, Indian GST (Mod-36 GSTIN, CGST/SGST/IGST,
              Indian Lakhs/Crores words) & Prompt-Injection Invariants
  -> Layer 3: Selective Multi-View OCR 3.0 Re-Read (triggered only on flagged fields;
              combines targeted prompt re-read + zoomed high-contrast field crop)
  -> Layer 4: Split-Conformal Selective Risk Control (calibrated on a held-out calib split
              to control Silent Error Rate <= alpha)
```

## Live `bharatgenai/Patram1.5-7B` Results

Evaluated on live **`bharatgenai/Patram1.5-7B`** (`float16`, Kaggle `2× Tesla T4`, 31.3 GB VRAM, 260 logged live inference traces in `results/patram15_traces.jsonl`, target $\alpha = 2\%$):

### 1. `SatyaPatra-GST-Live` (22 calib / 21 held-out synthetic Indian GST invoices across 7 stress categories = 231 test fields)

| Stage | Silent Error Rate ↓ | Selective Acc ↑ | Answerable Coverage ↑ | Human Review Share | Abstain F1 ↑ | Trap Catch ↑ | Inj Defense ↑ | AURC ↓ | Calls/Doc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_baseline` | **9.09%** | 90.91% | 100.0% | 0.0% | 0.0% | 0.0% | 66.7% | 0.0729 | 1.00 |
| `M1_native_abstention` | **5.88%** | 94.12% | 100.0% | 0.0% | 90.9% | 0.0% | 66.7% | 0.0488 | 1.00 |
| `M2_token_logprob` | **3.76%** | 96.24% | 96.8% | 3.5% | 90.9% | 33.3% | 66.7% | 0.0276 | 1.00 |
| `M3_invariants` | **0.00%** | **100.00%** | **92.1%** | **9.5%** | **90.9%** | **100.0%** | **100.0%** | **0.0038** | **1.00** |
| `M4_full_satyapatra` | **0.00%** | **100.00%** | 91.2% | 10.4% | **90.9%** | **100.0%** | **100.0%** | **0.0038** | 2.19 |

*(Note: `SatyaPatra-GST-Live` evaluates 21 held-out synthetic invoices. On the 3 held-out prompt-injection invoices, Patram 1.5 natively ignored the injected override values, while `M0–M2` failed to flag the attack and missed a concurrent 1-char GSTIN typo on `trap_04`; `M3/M4` flagged the embedded attack on 3/3 documents and caught the GSTIN error.)*

### 2. Public `CORD-v2-Track3-Live` (`naver-clova-ix/cord-v2` official test split: 6 calib / 18 test receipts)

| Stage | Silent Error Rate ↓ | Selective Acc ↑ | Answerable Coverage ↑ | Human Review Share | Abstain F1 ↑ | AURC ↓ | Calls/Doc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M0_baseline` | **25.93%** | 74.07% | 100.0% | 0.0% | 0.0% | 0.2426 | 1.00 |
| `M1_native_abstention` | **29.55%** | 70.45% | 100.0% | 0.0% | **58.8%** | 0.2519 | 1.00 |
| `M2_token_logprob` | **10.53%** | **89.47%** | 53.3% | 46.3% | **58.8%** | 0.2018 | 1.00 |
| `M3_invariants` | **20.69%** | 79.31% | **70.0%** | 27.8% | **58.8%** | **0.1718** | 1.00 |
| `M4_full_satyapatra` | **22.58%** | 77.42% | **70.0%** | **24.1%** | **58.8%** | **0.1718** | 1.67 |

*(Honest note on public `CORD v2`: we did **not** meet our 2% SER target on real receipts. `M2` token log-probabilities helped most — cutting SER from 25.93% to 10.53%, though sending 46.3% of fields to human review — while `M3/M4` had higher SER (20.69%/22.58%) despite lower AURC (`0.1718`), because the 6-receipt calibration split had only `n=14` eligible fields and receipt math checks passed when Patram inferred an occluded total from unoccluded line items.)*

### Live Result Plots (`bharatgenai/Patram1.5-7B`)

![SatyaPatra GST Risk-Coverage Curve](results/gst_live/plots/risk_coverage_curve.png)

![SatyaPatra GST 5-Stage Ablation](results/gst_live/plots/ablation_comparison.png)

![SatyaPatra GST Per-Category Silent Errors](results/gst_live/plots/category_silent_errors.png)

## Benchmarks & Data Policy

- **Synthetic Indian GST Suite (`SatyaPatra-GST-90`)**: 90 100% synthetic invoices with fictional entities and synthetic Mod-36 GSTINs (no real Aadhaar, PAN, bank, or medical data) across 7 categories: `clean_en`, `bilingual_hi_en`, `degraded_scan`, `missing_fields`, `source_error_trap`, `extreme_illegible`, and `prompt_injection_trap`.
- **Public Receipt Benchmark (`CORD-v2-Track3-60`)**: Sampled strictly from the official `naver-clova-ix/cord-v2` test split (CC-BY-4.0; no training on test data), with clean, mobile-degraded, and occluded-total subsets.
- Stratified 25% calibration / 75% held-out test split for conformal threshold fitting.

## Setup

```bash
# Core dependencies
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# GPU dependencies for live Patram 1.5 inference (Kaggle 2xT4 / Colab T4 / 20GB+ GPU)
pip install -r requirements-gpu.txt
export HF_TOKEN="hf_..."
```

## Reproducing Results

Run the full 5-stage ablation (`M0_baseline` -> `M1_native_abstention` -> `M2_token_logprob` -> `M3_invariants` -> `M4_full_satyapatra`):

```bash
# Live Patram 1.5 via Hugging Face Transformers (auto fp16/bf16)
python run_eval.py --mode live --dataset both --cache-path results/patram15_traces.jsonl

# Live Patram 1.5 in 4-bit NF4 (single 16GB T4 GPU)
python run_eval.py --mode live --load-in-4bit --dataset both --cache-path results/patram15_traces.jsonl

# Live Patram 1.5 via vLLM server (`vllm serve bharatgenai/Patram1.5-7B --trust-remote-code`)
python run_eval.py --mode vllm --vllm-url http://localhost:8000/v1 --dataset both

# Offline deterministic replay from saved Patram 1.5 traces (CPU, no GPU required)
python run_eval.py --mode replay --cache-path results/patram15_traces.jsonl --dataset gst

# Replay BOTH synthetic GST and public CORD v2 (requires `pip install datasets` for official cord-v2 images)
python run_eval.py --mode replay --cache-path results/patram15_traces.jsonl --dataset both
```

## Testing Unseen Documents

```bash
python verify_doc.py --image path/to/invoice.png --mode live
# Optional 4-bit mode for 16GB GPUs:
python verify_doc.py --image path/to/invoice.png --mode live --load-in-4bit
```

## Interactive Audit UI & Cloud Notebook

- **Streamlit UI:** First generate the synthetic invoice images locally via `python run_eval.py --mode replay --dataset gst` (generated PNGs are gitignored so the repo stays lightweight), then run `streamlit run app.py`.
- **Kaggle / Colab Notebook:** `notebooks/kaggle_patram15_eval.ipynb`
- **Unit Tests:** `pytest -v`

## Repository Layout

- `satyapatra/quality_gate.py` — Layer 0 scan quality scoring, deskew/CLAHE remediation, semantic field crops
- `satyapatra/patram_client.py` — Patram 1.5 HF & vLLM backends with token logprob alignment and JSONL trace caching
- `satyapatra/prompts.py` — Baseline, sandboxed OCR 3.0, and single-field re-read prompt templates
- `satyapatra/gst_utils.py` — Indian GSTIN Mod-36 checksums, state codes, Indian numbering parsers
- `satyapatra/invariants.py` — Deterministic financial, tax, and prompt-injection checks with blame attribution
- `satyapatra/selective_verifier.py` — Selective multi-view OCR 3.0 re-read and self-correction
- `satyapatra/conformal.py` — Multi-signal risk scoring and split-conformal threshold calibration
- `satyapatra/pipeline.py` — End-to-end 5-layer pipeline and ablation presets
- `satyapatra/data/` — Synthetic GST-90 generator, scan degradations, and CORD v2 loader
- `satyapatra/eval/` — Selective prediction metrics (SER, Selective Acc, AURC, Abstention F1), ablation runner, plots
- `run_eval.py`, `verify_doc.py`, `app.py` — Evaluation CLI, unseen-doc CLI, and Streamlit auditor
