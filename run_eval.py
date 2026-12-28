#!/usr/bin/env python3
"""Single-command reproducible evaluation CLI for SatyaPatra (BharatGen Patram Innovision Track 3).

Examples:
  # 1. Live Patram 1.5 (Hugging Face open weights on Kaggle 2xT4 or 20GB+ GPU)
  python run_eval.py --mode live --dataset both --cache-path results/patram15_traces.jsonl

  # 2. Live Patram 1.5 in 4-bit NF4 (Single Colab T4 16GB GPU)
  python run_eval.py --mode live --load-in-4bit --dataset gst --cache-path results/patram15_traces.jsonl

  # 3. Live Patram 1.5 via vLLM server (`vllm serve bharatgenai/Patram1.5-7B --trust-remote-code`)
  python run_eval.py --mode vllm --vllm-url http://localhost:8000/v1 --dataset both

  # 4. Instant offline deterministic replay of saved live Patram 1.5 traces (CPU, ~2 seconds)
  python run_eval.py --mode replay --cache-path results/patram15_traces.jsonl --dataset gst

  # 5. Local CI / dry-run pipeline test without GPU (clearly labeled as simulated)
  python run_eval.py --mode dryrun --dataset gst
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import sys
from pathlib import Path

from satyapatra.data.cord_loader import prepare_cord_benchmark
from satyapatra.data.gst_generator import generate_gst_benchmark
from satyapatra.eval.runner import format_ablation_markdown_table, run_benchmark_ablation
from satyapatra.patram_client import (
    BasePatramBackend,
    HuggingFacePatramBackend,
    ReplayPatramBackend,
    SimulatedPatramBackend,
    VLLMPatramBackend,
)
from satyapatra.pipeline import PipelineConfig


def _load_or_build_gst(data_dir: Path, seed: int, regenerate: bool = False):
    manifest = data_dir / "gst90" / "manifest.json"
    if manifest.exists() and not regenerate:
        with open(manifest, "r", encoding="utf-8") as f:
            return json.load(f)["records"]
    return generate_gst_benchmark(data_dir / "gst90", seed=seed)


def _load_or_build_cord(
    data_dir: Path,
    seed: int,
    n_clean: int = 8,
    n_degraded: int = 8,
    n_occluded: int = 8,
    regenerate: bool = False,
):
    tag = f"cord{n_clean + n_degraded + n_occluded}"
    manifest = data_dir / tag / "manifest.json"
    if manifest.exists() and not regenerate:
        with open(manifest, "r", encoding="utf-8") as f:
            return json.load(f)["records"]
    return prepare_cord_benchmark(
        data_dir / tag,
        n_clean=n_clean,
        n_degraded=n_degraded,
        n_occluded=n_occluded,
        seed=seed,
    )


def _build_backend(args: argparse.Namespace) -> BasePatramBackend:
    if args.mode == "live":
        return HuggingFacePatramBackend(
            model_id=args.model_id,
            load_in_4bit=args.load_in_4bit,
            cache_path=args.cache_path,
        )
    if args.mode == "vllm":
        return VLLMPatramBackend(
            base_url=args.vllm_url,
            model_id=args.model_id,
            cache_path=args.cache_path,
        )
    if args.mode == "replay":
        if not args.cache_path or not Path(args.cache_path).exists():
            print(
                f"ERROR: Replay trace file not found at '{args.cache_path}'. "
                "Run with --mode live on GPU first to capture live Patram 1.5 traces.",
                file=sys.stderr,
            )
            sys.exit(1)
        return ReplayPatramBackend(cache_path=args.cache_path)

    print("=" * 78)
    print("  [DRY-RUN / SIMULATED CI BACKEND — NOT LIVE PATRAM 1.5 BENCHMARK RESULTS]")
    print("  Use --mode live (Kaggle 2xT4 / Colab T4) or --mode vllm for real Patram 1.5.")
    print("=" * 78)
    return SimulatedPatramBackend(seed=args.seed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SatyaPatra: Reproducible Track 3 Evaluation Script for BharatGen Patram 1.5"
    )
    parser.add_argument(
        "--mode",
        choices=["live", "vllm", "replay", "dryrun"],
        default="live",
        help="Execution backend: live HF Patram 1.5, vLLM server, replay cache, or CPU dryrun",
    )
    parser.add_argument(
        "--dataset",
        choices=["gst", "cord", "both"],
        default="gst",
        help="Benchmark suite: synthetic Indian GST, public CORD v2, or both",
    )
    parser.add_argument("--model-id", default="bharatgenai/Patram1.5-7B")
    parser.add_argument("--load-in-4bit", action="store_true", help="4-bit NF4 quantization for 16GB T4 GPUs")
    parser.add_argument("--vllm-url", default="http://localhost:8000/v1")
    parser.add_argument("--cache-path", default="results/patram15_traces.jsonl")
    parser.add_argument("--data-dir", default="data/generated")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--target-alpha", type=float, default=0.02, help="Conformal target Silent Error Rate")
    parser.add_argument(
        "--calibration-method",
        choices=["clopper_pearson_ucb", "legacy_heuristic"],
        default="clopper_pearson_ucb",
        help="Calibration method: exact Clopper-Pearson + Holm-Bonferroni UCB (default) or legacy heuristic (for historical M0-M4 replay parity)",
    )
    parser.add_argument(
        "--calibration-delta",
        type=float,
        default=0.10,
        help="Failure probability delta for Clopper-Pearson UCB (default 0.10 = 90%% confidence)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regenerate-data", action="store_true")
    parser.add_argument(
        "--test-per-cat",
        type=int,
        default=-1,
        help="Stratified test docs per GST category (defaults to 3 in replay mode to match cached live traces, 0=all)",
    )
    parser.add_argument(
        "--cord-per-cat",
        type=int,
        default=8,
        help="Receipts per CORD v2 category (clean/degraded/occluded; default 8 = 24 docs matching cached live traces)",
    )
    parser.add_argument(
        "--single-crop-reread",
        action="store_true",
        help="Use fast single zoomed-crop OCR 3.0 re-read (enabled automatically in replay mode)",
    )
    parser.add_argument(
        "--include-v2",
        action="store_true",
        help="Include Phase 2 M4_improved_reread and Phase 3 M5_evidence_aware alongside M0-M4 baselines",
    )
    parser.add_argument("--max-docs", type=int, default=0, help="Optional cap for quick smoke tests (0=all)")
    args = parser.parse_args()

    if args.mode == "replay" or args.single_crop_reread:
        _orig_preset = PipelineConfig.preset

        @classmethod  # type: ignore[misc]
        def _fast_preset(cls, name, conformal=None):
            cfg = _orig_preset(name, conformal=conformal)
            cfg.use_two_view_reread = False
            cfg.max_reread_fields_per_doc = 2
            return cfg

        PipelineConfig.preset = _fast_preset  # type: ignore[assignment]

    data_dir = Path(args.data_dir)
    out_root = Path(args.output_dir)
    backend = _build_backend(args)

    suites = ["gst", "cord"] if args.dataset == "both" else [args.dataset]
    for suite in suites:
        if suite == "gst":
            records = _load_or_build_gst(data_dir, seed=args.seed, regenerate=args.regenerate_data)
            test_per_cat = 3 if (args.test_per_cat == -1 and args.mode == "replay") else max(0, args.test_per_cat)
            if test_per_cat > 0:
                calib_recs = [r for r in records if r.get("split") == "calib"]
                by_cat = defaultdict(list)
                for r in records:
                    if r.get("split") != "calib":
                        by_cat[r["category"]].append(r)
                records = calib_recs + [r for c in sorted(by_cat) for r in by_cat[c][:test_per_cat]]
            bname = "SatyaPatra-GST-Live" if args.mode in ("live", "vllm", "replay") else "SatyaPatra-GST-90"
            sub_out = out_root / f"gst_{args.mode}"
        else:
            records = _load_or_build_cord(
                data_dir,
                seed=args.seed,
                n_clean=args.cord_per_cat,
                n_degraded=args.cord_per_cat,
                n_occluded=args.cord_per_cat,
                regenerate=args.regenerate_data,
            )
            bname = "CORD-v2-Track3-Live"
            sub_out = out_root / f"cord_{args.mode}"

        if args.max_docs > 0:
            records = records[: args.max_docs]

        modes_to_run = (
            [
                "M0_baseline",
                "M1_native_abstention",
                "M2_token_logprob",
                "M3_invariants",
                "M4_full_satyapatra",
                "M4_improved_reread",
                "M5_evidence_aware",
            ]
            if args.include_v2
            else None
        )
        report = run_benchmark_ablation(
            records=records,
            backend=backend,
            output_dir=sub_out,
            benchmark_name=bname,
            target_alpha=args.target_alpha,
            modes=modes_to_run,
            calibration_method=args.calibration_method,
            calibration_delta=args.calibration_delta,
        )
        md_table = format_ablation_markdown_table(report)
        print("\n" + md_table + "\n")
        with open(sub_out / "ablation_table.md", "w", encoding="utf-8") as f:
            f.write(md_table + "\n")
        print(f"Saved full metrics, failure cases, and plots to: {sub_out.resolve()}")


if __name__ == "__main__":
    main()
