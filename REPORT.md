# SatyaPatra: Evidence-Aware Verification & Empirical Selective Routing for BharatGen Patram 1.5

**Track 3: Zero Silent Errors · Patram Innovision Hackathon by BharatGen (2026)**
**Code Repository:** `https://github.com/codebyraunak/satyapatra` · **Model:** `bharatgenai/Patram1.5-7B`

---

## 1. Problem & Real-World Impact in India

Indian MSMEs, banks, insurers, and accounting teams process hundreds of millions of GST tax invoices and bills monthly. In automated workflows, **a silent wrong value** — a ₹2 tax misread (`1946.2` vs. `1948.2`), a flipped character in a 15-digit GSTIN, an occluded total inferred by arithmetic guessing, a vendor's printed arithmetic typo, or an unflagged prompt injection hidden in vendor remarks — causes GST Input Tax Credit (ITC) mismatch notices, wrongful disbursements, and audit penalties.

BharatGen's **Patram 1.5 (`bharatgenai/Patram1.5-7B`)** reads page images end-to-end without an external OCR stage. Across noisy scans, missing fields, printed source errors, and adversarial notes, raw Patram 1.5 produced an observed **9.09% Silent Error Rate** on 21 held-out synthetic Indian GST invoices and **25.93%** on 18 stressed public `CORD v2` receipts. **SatyaPatra** keeps Patram 1.5 as the sole document reader and wraps it in a 5-layer evidence-aware verification pipeline returning every field with an explicit 3-state routing decision (`AUTO_ACCEPT`, `ESCALATE_REVIEW`, `ABSTAIN_UNANSWERABLE`) and a 5-state visual-evidence label.

---

## 2. Architecture & Technical Contributions

1. **Layer 0 — Scan Quality Gate & Local Occlusion Screening (CPU):** Quantifies Laplacian blur, Hough skew, exposure, and dark occlusion; auto-deskews and normalizes degraded scans only when needed; runs a fast region-level ink-blot and horizontal smudge-strip check on financial zones.
2. **Layer 1 — Sandboxed OCR 3.0 Extraction + Exact OLMo-3 Token LogProbs (0 extra passes):** Extracts structured JSON with native abstention (`"NOT_PRESENT"` / `"UNREADABLE"`) while aligning generated token probabilities and Shannon entropies (`output_scores=True`) directly onto each JSON field value span.
3. **Layer 2 & 2.5 — Deterministic Financial/GST/Injection Invariants + Evidence-Aware Grounding:** Checks line-item multiplication, subtotal closure, `(subtotal - discount) + CGST + SGST + IGST == grand_total` with **surgical blame attribution**, 15-char Indian **Mod-36 GSTIN checksum & state regime rules**, date order, Indian Lakhs/Crores amount-in-words (`<= 0.10 INR`), CORD closure, and an indirect prompt-injection guard. Our **5-state `VisualEvidenceStatus` gate** (`DIRECT_VISIBLE`, `PARTIAL_VISIBLE`, `UNREADABLE`, `INFERRED_FROM_OTHER_FIELDS`, `ARITHMETIC_ONLY_UNVERIFIED`) ensures passing math checks **never** discount risk or trigger auto-accept when an algebraically derivable field has $>1$-bit token uncertainty (`min_tok_p < 0.75` and `max_entropy > 0.72` nats) or physical region occlusion.
4. **Layer 3 — Selective Crop-First OCR 3.0 Rereading (`M4_improved_reread`):** Skips extra calls on invariant-verified fields; on flagged fields, parses both dict JSON and bare JSON scalars (fixing an `83.2%` live Patram response drop discovered in our trace audit), applies locale-aware CORD IDR normalization, and only accepts a repair when deterministic invariants strictly improve.
5. **Layer 4 — Empirical Bonferroni Clopper-Pearson Grid Screening (Fail-Closed):** Evaluates exact one-sided Clopper-Pearson Binomial upper confidence bounds at uniform Bonferroni level $\delta / G$ (`G = 6`, $\delta = 0.10$) across a fixed grid `(0.15..0.65)`. When sample count $n < m_{\min} = 203$ (`INSUFFICIENT_DATA`) or no threshold meets `bonf_ucb <= alpha` (`TARGET_UNATTAINABLE`), SatyaPatra fails closed (`tau = -1.00`, escalating all non-abstained fields). **Because fields within a document are correlated and the calibration split was reused across `M2–M5`, we label all results as empirical (`has_formal_guarantee = False`) and do not claim a formal 2% real-world SER guarantee.**

**Honest Novelty Scope:** Image preprocessing, token entropy, Mod-36 checksums, Clopper-Pearson bounds, and Wilson CIs are established methods. Our concrete engineering contributions are their unified integration around `Patram1.5-7B`, JSON-value-span logit alignment, surgical blame attribution, bare-scalar invariant-verified self-correction, and the conservative 5-state visual-evidence gate preventing arithmetic self-consistency hallucinations.

---

## 3. Live `bharatgenai/Patram1.5-7B` Empirical Benchmarks (Field-Level vs. Document-Level Separated)

All evaluations replay the **same 260 live `bharatgenai/Patram1.5-7B` traces** (`float16`, Kaggle `2× Tesla T4`, 31.3 GB VRAM; `results/patram15_traces.jsonl`) with 4-way split-leakage verification (`doc_id`, `image_path`, source index, SHA-256 bytes) and strict stripping of ground-truth labels before inference. Historical `M0–M4` baselines (`results/gst_live/`, `results/cord24_live/`) remain untouched.

### Table 1: Field-Level Results on `SatyaPatra-GST-Live` (22 calib docs / 230 fields; 21 held-out synthetic test docs / 231 fields)

| Stage | Calib Status | $\hat{\tau}$ | Observed SER (`k/n`) ↓ | Test 1-Sided 95% CP UCB | Test 2-Sided 95% Wilson CI | Coverage ↑ | HumRev ↓ | Abstain F1 ↑ | AURC ↓ | Calls | Verified Corr |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `M0_baseline` *(raw)* | None | — | **9.09%** (`21/231`) | 12.83% | `[6.02, 13.50]%` | 100.0% | 0.0% | 0.0% | 0.0729 | 1.00 | 0 |
| `M1_native_abstention` | None | — | **5.88%** (`13/221`) | 9.19% | `[3.47, 9.80]%` | 100.0% | 0.0% | 90.9% | 0.0488 | 1.00 | 0 |
| `M2_token_logprob` *(legacy)* | Heuristic | 0.45 | 3.76% (`8/213`) | 6.67% | `[1.92, 7.23]%` | 96.8% | 3.5% | 90.9% | 0.0276 | 1.00 | 0 |
| `M2_token_logprob` *(CP Grid)* | `UNATTAINABLE` | -1.00 | **0.00%** (`0/0`) | 100.0% | `[0.00, 100.0]%` | 0.0% | 95.7% | 90.9% | 0.0276 | 1.00 | 0 |
| `M3_invariants` *(CP Grid)* | `CALIBRATED` *(emp.)* | 0.45 | **0.00%** (`0/197`) | 1.51% | `[0.00, 1.91]%` | 91.2% | 10.4% | 90.9% | 0.0038 | **1.00** | 0 |
| `M4_full_satyapatra` *(legacy)* | `CALIBRATED` *(emp.)* | 0.65 | **0.00%** (`0/197`) | 1.51% | `[0.00, 1.91]%` | 91.2% | 10.4% | 90.9% | 0.0038 | 2.19 | 0 |
| **`M4_improved_reread`** | `CALIBRATED` *(emp.)* | 0.65 | **0.00%** (`0/203`) | 1.46% | `[0.00, 1.86]%` | **94.0%** | **6.9%** | **100.0%** | **0.0016** | 2.19 | **4** (+2 abs) |
| **`M5_evidence_aware`** | `CALIBRATED` *(emp.)* | 0.65 | **0.00%** (`0/200`) | **1.49%** | `[0.00, 1.88]%` | **92.6%** | **8.2%** | **100.0%** | **0.0016** | 2.19 | **4** (+2 abs) |

### Table 2: Field-Level Results on Public `CORD-v2-Track3-Live` (`naver-clova-ix/cord-v2` test split: 6 calib / 18 test receipts = 54 fields)

| Stage & Threshold Regime | Calib Status | $\hat{\tau}$ | Observed SER (`k/n`) ↓ | Test 1-Sided 95% CP UCB | Test 2-Sided 95% Wilson CI | Coverage ↑ | HumRev | Abstain F1 ↑ | AURC ↓ | Calls |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `M0_baseline` (Raw Patram 1.5) | None | — | **25.93%** (`14/54`) | 37.53% | `[16.12, 38.93]%` | 100.0% | 0.0% | 0.0% | 0.2426 | 1.00 |
| `M1_native_abstention` | None | — | 29.55% (`13/44`) | 42.82% | `[18.16, 44.22]%` | 100.0% | 0.0% | 58.8% | 0.2519 | 1.00 |
| `M2_token_logprob` *(legacy)* | Heuristic | 0.20 | 10.53% (`2/19`) | 29.58% | `[2.94, 31.39]%` | 53.3% | 46.3% | 58.8% | 0.2018 | 1.00 |
| `M3_invariants` *(legacy)* | Heuristic | 0.37 | 20.69% (`6/29`) | 36.80% | `[9.85, 38.39]%` | 70.0% | 27.8% | 58.8% | 0.1718 | 1.00 |
| `M4_full_satyapatra` *(legacy)* | Heuristic | 0.65 | 22.58% (`7/31`) | 38.26% | `[11.40, 39.81]%` | 70.0% | 24.1% | 58.8% | 0.1718 | 1.67 |
| **`M5_evidence_aware`** *(legacy)* | Heuristic | 0.08 | **0.00%** (`0/9`) | **28.31%** | `[0.00, 29.91]%` | **30.0%** | **64.8%** | 58.8% | **0.1342** | 1.67 |
| **`M3/M4/M5`** *(Bonferroni CP Grid)* | **`INSUFFICIENT_DATA`** | -1.00 | **0.00%** (`0/0`) | 100.0% | `[0.00, 100.0]%` | 0.0% | 81.5% | 58.8% | **0.1342** *(M5)* | 1.0–1.7 |

### Table 3: Separate Document-Level Empirical Outcomes (`M5_evidence_aware`)

| Benchmark & Regime | Held-Out Test Docs | Fully Auto-Accepted Docs | Escalated Docs | Abstained Docs | Docs with Any Silent Error | 1-Sided 95% CP UCB (Auto-Accepted Docs) | 1-Sided 95% CP UCB (All Test Docs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SatyaPatra-GST-Live` (CP Grid) | 21 | **8** (`38.1%`) | 11 (`52.4%`) | 2 (`9.5%`) | **0** | **31.23%** (`0/8`) | **13.29%** (`0/21`) |
| `CORD-v2-Track3-Live` (CP Grid) | 18 | **0** (`0.0%`, fail-closed) | 17 (`94.4%`) | 1 (`5.6%`) | **0** | 100.0% (`0/0`) | 15.33% (`0/18`) |
| `CORD-v2-Track3-Live` (Legacy) | 18 | **1** (`5.6%`) | 16 (`88.9%`) | 1 (`5.6%`) | **0** | **95.00%** (`0/1`) | **15.33%** (`0/18`) |

---

## 4. Exact Statistical Audit & Limitations

1. **Exact Calibration Bounds (`0` Errors in `218` GST Calibration Fields vs. `0` in `22` Calibration Documents):**
   - For `k = 0, m = 218` accepted calibration fields: single-threshold one-sided 90% Clopper-Pearson UCB = **`1.05%`**, one-sided 95% CP UCB = **`1.36%`**, two-sided 95% CP upper bound = **`1.68%`**, and 6-grid Bonferroni 90% CP UCB ($\delta/6 = 0.0167$) = **`1.86%`**. (Note: `1.88%` is the held-out test 2-sided 95% Wilson upper bound on `0/200` accepted test fields, whose exact 1-sided 95% CP UCB is `1.49%` and 2-sided 95% CP upper bound is `1.83%`.)
   - Across the **`22` independent GST calibration documents** (`0/22` error docs), the single-threshold 90% CP UCB is **`9.94%`** (95% CP UCB: `12.73%`) and the 6-grid Bonferroni UCB is **`16.98%`**. Together with calibration split reuse across `M2–M5`, **no formal finite-sample 2% SER guarantee can be claimed**.
2. **CORD Small Sample Size & Trade-Offs:** CORD's 6 calibration receipts (`n=14` fields) rightly trigger `INSUFFICIENT_DATA` (`tau=-1.00`). Under legacy heuristic gating (`tau=0.08`), `M5_evidence_aware` achieves **`0.00%` observed SER (`0/9` fields)** and cuts AURC from `0.1718 → 0.1342`, but at **`30.0%` coverage**, **`64.8%` human review**, and a wide 1-sided 95% CP UCB of `28.31%` (`29.91%` Wilson).
3. **Layout-Dependent Cropping, Synthetic Scope & Proposed 1,047-Document Suite:** Crop rereading recovered **4 real Mod-36-verified GSTINs + 2 abstentions (`0` bad changes)** on structured synthetic GST invoices, but **0 recoveries** on CORD receipts (`+0.67` calls/doc, `+10.1s`). Our proposed CC-BY-4.0 multi-layout evaluation (`FATURA` 500 docs + full `CORD v2` 200 docs + `SROIE` 347 docs = **1,047 documents** in `docs/INDEPENDENT_EVALUATION_PROTOCOL.md`) is **not yet executed on live GPU**.
