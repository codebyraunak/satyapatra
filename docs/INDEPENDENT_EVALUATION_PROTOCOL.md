# Independent Multi-Layout Evaluation Protocol (Phase 4)

> **Status:** Proposed evaluation protocol with verified dataset provenance, licences, leakage checks, and sample-size calculations. **Not yet executed on live GPU** — no unexecuted metrics are claimed here. Existing live `bharatgenai/Patram1.5-7B` results remain strictly scoped to `SatyaPatra-GST-Live` (22 calib / 21 test synthetic invoices) and `CORD-v2-Track3-Live` (6 calib / 18 test real receipts).

---

## 1. Why a Larger Independent Evaluation Is Necessary

Our current live benchmarks have two clear statistical limitations that any strict technical judge will identify:
1. **Single-generator synthetic bias (`SatyaPatra-GST-Live`):** All 21 held-out GST invoices come from our own layout template (`satyapatra/data/gst_generator.py`). Fixed-quadrant cropping (`make_enhanced_field_view`) and Indian GST invariants fit this layout cleanly, but real-world invoices vary wildly in header placement, fonts, stamps, and tables.
2. **Small real-world calibration & test counts (`CORD-v2-Track3-Live`):** Only 6 calibration receipts (`n = 14` eligible fields) and 18 test receipts (`54` field slots). Under Bonferroni-adjusted Clopper-Pearson grid screening at $\alpha = 0.02, \delta = 0.10, G = 6$, meeting the bound with zero errors requires at least **$m \ge 203$ independent units** ($m \ge 114$ even for a single fixed threshold $G = 1$). At the **document level** (accounting for within-document field correlation), our 22 GST calibration documents (`0/22` error docs) yield a single-threshold 90% Clopper-Pearson UCB of `9.94%` and a 6-grid Bonferroni UCB of `16.98%` — and because the split was reused across ablations, our current results are strictly **empirical**, not a formal 2% real-world SER guarantee.

---

## 2. Public Document Dataset Licence & Provenance Audit

| Dataset | Domain & Layout Diversity | Size (Official Splits) | Ground-Truth Quality & Known Noise | Licence / Permitted Use | Suitable for SatyaPatra Independent Eval? |
|---|---|---|---|---|---|
| **CORD v2** (`naver-clova-ix/cord-v2`) | Real Indonesian/English retail receipts; diverse thermal layouts, folded paper, dark backgrounds | 1,000 total (800 train / 100 val / **100 test**) | High-quality hierarchical JSON (`menu`, `sub_total`, `total`); IDR `.` thousands separator requires locale normalization; optional fields (`subtotal`, `tax`) often absent (`null`). | **CC-BY-4.0** (NAVER CLOVA; academic & commercial with attribution) | **Yes — Primary real-receipt suite.** Expand from 24 to **full 100 official test receipts** (plus official `val` split of 100 receipts strictly for calibration — zero test leakage!). |
| **FATURA** (Limam et al., Zenodo / HF) | Multi-layout invoices across **50 distinct invoice templates** (tables, headers, currencies, logos) | **10,000 images** across 50 templates | Clean programmatic bounding boxes & structured JSON (`subtotal`, `tax`, `total`, `date`, `invoice_number`). Synthetic, but *authored independently* by a third-party research group (zero self-generator bias). | **CC-BY-4.0** (Zenodo / Hugging Face) | **Yes — Primary multi-layout invoice suite.** Sample **500 docs across all 50 templates** with **template-disjoint calibration/test split** (25 templates calib / 25 unseen templates test!). |
| **SROIE** (ICDAR 2019 Task 3) | Real scanned English commercial receipts (Malaysia/SEA retail) | 973 total (626 train / **347 test**) | 4 fields (`company`, `date`, `address`, `total`). Known minor annotation quirks (tax-inclusive vs. rounding, occasional OCR typos in GT strings). | **CC-BY-4.0** / ICDAR 2019 open research mirrors (verify mirror metadata before redistribution) | **Yes — Secondary real-receipt generalization suite** (total & date extraction across 347 unseen layouts; no line-item math invariants, isolating token logprob + visual evidence gating). |
| **FUNSD** (EPFL-LTS5) | Noisy scanned archival forms (subset of RVL-CDIP) | 199 forms (149 train / 50 test) | Key-value entity linking; no standardized financial totals schema. | **Non-Commercial Research & Educational Only** | **No for financial totals / commercial-safe bundle** (non-commercial licence & non-invoice schema). |
| **DocVQA** (UAB / IIIT-H) | Mixed industry documents (letters, reports, tables, forms) | 12,767 images / 50,000 QA pairs | Free-form VQA answers; exact-string ANLS matching; not structured financial extraction. | Governed by UCSF Industry Documents Library / academic challenge terms | **Optional future work** for general QA abstention, not core financial-invariant benchmarking. |
| **Kleister (NDA / Charity)** | Multi-page born-digital & scanned legal/financial PDFs | 540 NDAs / 2,778 Charity reports | Document-level KIE without page-level coordinates; multi-page PDFs exceed single-page VLM framing. | Public SEC / Charity Commission records (research benchmark) | **Future multi-page extension** once multi-page routing is added. |
| **RVL-CDIP** | 16-class grayscale scanned tobacco archive (25k invoices) | 400,000 images | **Classification labels only** (no key-value extraction ground truth). | Legacy Tobacco Document Library (no modern OSI/CC stamp) | **No** (no field-level KIE ground truth). |
| **IIIT-Indic OCR / STR** | Indian scripts (Devanagari, Tamil, Telugu, etc.) word/scene crops | Varies by sub-release | Word/line OCR only; no full-page GST invoice financial schema. | Non-commercial academic / CC-BY (varies by subset) | **Not directly applicable** to full-page financial invariant checks (relevant only for Indic OCR sub-benchmarks). |

---

## 3. Proposed Larger Independent Evaluation Suite (1,047 Documents: 450 Calib / 597 Test — Not Yet Executed)

To eliminate single-generator bias, prevent calibration reuse, and evaluate **document-level** calibration on untouched data, we specify a 3-tier benchmark using exclusively **CC-BY-4.0** public datasets:

| Tier | Source Dataset | Calibration Split (Disjoint, Single-Use) | Held-Out Test Split | Document Conditions | What It Tests |
|---|---|---:|---:|---|---|
| **Tier A: Multi-Layout Invoices** | `FATURA` (CC-BY-4.0, 50 independent templates) | **250 docs** (Templates 1–25) | **250 docs** (Templates 26–50 — **unseen layouts!**) | 50% clean, 30% mobile-degraded (`degrade_mobile_scan`), 20% occluded total / planted math trap | Breaks fixed-quadrant crop assumptions; provides $\ge 203$ independent calibration documents for untouched **document-level** threshold fitting at $\alpha = 0.02, \delta = 0.10, G = 6$. |
| **Tier B: Real Receipts (Rich Math)** | `CORD v2` (CC-BY-4.0, official `val` + `test`) | **100 docs** (official `val` split) | **100 docs** (official `test` split) | 40% clean, 35% mobile-degraded, 25% occluded total (`apply_region_occlusion`) | Real-world receipt layouts, Indonesian Rupiah formatting, evidence-aware occlusion gating (`M5_evidence_aware`). |
| **Tier C: Real Receipts (Cross-Domain)** | `SROIE` (ICDAR 2019, official `test`) | **100 docs** (from `train`) | **247 docs** (from `test`) | Native real-world scanner noise, faded thermal ink, folds | Pure out-of-distribution generalization without line-item math checks. |
| **Total** | 3 independent public sources | **450 calib docs** | **597 test docs** | Multi-layout, multi-locale, clean + degraded + occluded | Separate field-level and document-level statistical power. |

### Sample-Size Justification (Exact Clopper-Pearson + Bonferroni Grid Adjustment)
- For target risk $\alpha = 0.02$, failure probability $\delta = 0.10$, grid size $G = 6$: $m_{\min}(k=0) = \lceil \ln(0.10/6) / \ln(0.98) \rceil = 203$ independent units (and calibration must be single-use, never reused across model design iterations).
- For $\alpha = 0.05$, $\delta = 0.05$, grid size $G = 6$: $m_{\min}(k=0) = \lceil \ln(0.05/6) / \ln(0.95) \rceil = 107$ independent units ($m_{\min} = 94$ at $\delta = 0.10$).
- Thus **Tier A (`250` single-use calibration documents)** is the minimum scale required to test $\alpha = 2\%$ at the **independent document level**, while **Tier B (`100` CORD `val` documents)** reaches $\alpha = 5\%$ at $\delta = 0.10$.

---

## 4. Mandatory Leakage Checks, Confidence Intervals & Reporting Schema

All checks below are implemented in code (`satyapatra/eval/runner.py` and `satyapatra/eval/metrics.py`):
1. **Four-Way Split Leakage Guard + Inference Label Stripping:** `assert_split_disjoint` raises `ValueError` if calibration and test share any `doc_id`, `image_path`, public source index (`_idxNNN`), or SHA-256 image byte hash; `_inference_safe_context_meta` strips `ground_truth`, `trap_fields`, and `unanswerable_fields` before calling non-simulated backends.
2. **Exact Clopper-Pearson & Wilson 95% Bounds (Field-Level vs. Document-Level Separated):** Every `metrics_summary.json` reports both `clopper_pearson_bounds` and `wilson_ci` separately for field-level and document-level counts:
   - *Current `SatyaPatra-GST-Live` `M5_evidence_aware` test set:* Field-level observed SER = `0.00%` (`0/200` accepted fields; one-sided 95% CP UCB = `1.49%`, two-sided 95% CP `[0.00%, 1.83%]`, Wilson 95% `[0.00%, 1.88%]` under i.i.d.-field approximation). Document-level: `8/21` (`38.1%`) invoices auto-accepted with `0/8` silent-error docs (one-sided 95% CP UCB = `31.23%`; `0/21` overall docs = `13.29%`).
   - *Current `CORD-v2-Track3-Live` `M5_evidence_aware` test set (legacy heuristic isolation):* Field-level observed SER = `0.00%` (`0/9` accepted fields, `30.0%` coverage, `64.8%` human review; one-sided 95% CP UCB = `28.31%`, two-sided 95% CP `[0.00%, 33.63%]`, Wilson 95% `[0.00%, 29.91%]`) — showing why 18 test receipts are far too small for narrow bounds without executing Tiers A–C!
3. **Required Per-Category Breakdown & Failure Dossier:** Every run exports `per_category` metrics plus `failure_cases.json` documenting both `SILENT_ERROR` and `FALSE_ESCALATION_OR_ABSTENTION` with exact ground truth, extracted value, `evidence_status`, `risk_score`, and diagnostic reasons.

### Representative Real Failure Examples Already Observed (`CORD-v2-Track3-Live`)
1. **`cord_occluded_total_03_idx21` (Arithmetic Self-Consistency Hallucination):** Smudged total; Patram inferred `subtotal=38.0, tax=3.0, grand_total=41.0` (`38+3=41`, real receipt total was `38.000` with `3.000` iced tea!). Caught by Phase 3 `M5_evidence_aware` as `INFERRED_FROM_OTHER_FIELDS`.
2. **`cord_degraded_05_idx56` (Severe Receipt Blur):** Patram misread `grand_total = 1001.0` instead of `8999.0` on both full image and lower-65% crop; caught by `CORD_TOTAL_EQUATION` (`8181 + 818 != 1001`) and escalated, but not recovered by rereading.
3. **`cord_degraded_08_idx48` (IDR Scale + Crop Drift):** Primary read `subtotal=22.728, tax=2.272, grand_total=100.0` (GT `25000.0`); zoomed crop changed `grand_total` to `"75,000"` (still wrong!). Invariant check safely rejected the bad crop value and escalated.
4. **`cord_clean_08_idx15` (Receipt Total Confusion):** Clean receipt with `GT grand_total=63000.0`; Patram extracted `70.0` (likely reading a tender/cash line). Caught by `CORD_TOTAL_EQUATION` (`min_tok_p=0.65`) and escalated.

### Estimated Compute Budget to Execute Tiers A–C Live
- With `vllm serve bharatgenai/Patram1.5-7B --trust-remote-code` on a single `A100-40GB` / `L40S` (~2–4s/doc instead of 84s/doc in unbatched Kaggle T4 FP16), running all **1,047 documents** (450 calib + 597 test) takes **~45–70 minutes** and logs all traces to JSONL for deterministic CPU replay.
