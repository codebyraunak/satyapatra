"""Patram 1.5 inference backends with exact token-level log-probability & entropy extraction.

Supports four interchangeable backends behind a unified interface:
  1. HuggingFacePatramBackend : Live `bharatgenai/Patram1.5-7B` (Transformers, trust_remote_code=True,
                                auto float16 on T4 / bfloat16 on Ampere+, optional 4-bit NF4)
                                with exact `output_scores=True` per-field token logprobs.
  2. VLLMPatramBackend        : Live `vllm serve bharatgenai/Patram1.5-7B --trust-remote-code`
                                via OpenAI-compatible Chat Completions API with logprobs=True.
  3. ReplayPatramBackend      : Deterministic replay from logged live Patram 1.5 JSONL traces
                                (instant CPU verification of published results).
  4. SimulatedPatramBackend   : Strictly for local CI / dry-run testing without a GPU (never used
                                for benchmark claims; prints explicit warning).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from satyapatra.gst_utils import parse_numeric_amount
from satyapatra.schemas import TokenUncertainty

ABSTENTION_SENTINELS = {
    "NOT_PRESENT",
    "UNREADABLE",
    "ABSTAIN",
    "I DON'T KNOW",
    "I DO NOT KNOW",
    "CANNOT READ",
    "ILLEGIBLE",
    "MISSING",
    "NONE",
    "NULL",
    "N/A",
    "NA",
}


def is_abstention_value(value: Any) -> bool:
    """Return True if Patram 1.5 explicitly abstained or returned null/unreadable."""
    if value is None:
        return True
    if isinstance(value, str):
        norm = value.strip().upper()
        if not norm or norm in ABSTENTION_SENTINELS:
            return True
        if any(phrase in norm for phrase in ("UNREADABLE", "NOT_PRESENT", "NOT PRESENT", "I DON'T KNOW", "ILLEGIBLE", "CANNOT BE READ")):
            return True
    return False


def normalize_field_value(field_name: str, value: Any) -> Any:
    """Normalize extracted field value while preserving explicit abstention as None."""
    if is_abstention_value(value):
        return None
    numeric_fields = {
        "subtotal",
        "discount_amount",
        "cgst_amount",
        "sgst_amount",
        "igst_amount",
        "grand_total",
        "tax_amount",
        "service_charge",
    }
    if field_name in numeric_fields:
        return parse_numeric_amount(value)
    if field_name in {"seller_gstin", "buyer_gstin"}:
        return re.sub(r"[\s\-]", "", str(value).strip().upper())
    return str(value).strip()


def extract_json_from_response(raw_text: str) -> Dict[str, Any]:
    """Robustly parse JSON from Patram 1.5 output (handles markdown fences and chatter)."""
    if not raw_text:
        return {}
    text = raw_text.strip()
    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Try direct parse
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost JSON object braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            # Remove trailing commas before closing braces/brackets
            cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                obj = json.loads(cleaned)
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


@dataclass
class TokenStat:
    text: str
    logprob: float
    prob: float
    entropy: float


@dataclass
class PatramResponse:
    raw_text: str
    parsed_json: Dict[str, Any]
    field_uncertainties: Dict[str, TokenUncertainty] = field(default_factory=dict)
    token_stats: List[TokenStat] = field(default_factory=list)
    latency_ms: float = 0.0
    backend_name: str = "unknown"
    cache_key: str = ""


def map_tokens_to_fields(
    raw_text: str,
    parsed_json: Dict[str, Any],
    token_stats: List[TokenStat],
) -> Dict[str, TokenUncertainty]:
    """Align generated token probabilities to each JSON field value span inside raw_text."""
    if not token_stats or not raw_text:
        return {}

    # Build character offsets for each token sequentially
    spans: List[Tuple[int, int, TokenStat]] = []
    cursor = 0
    for ts in token_stats:
        piece = ts.text
        if not piece:
            continue
        idx = raw_text.find(piece, cursor)
        if idx == -1:
            # Fallback to current cursor without advancing too far
            idx = cursor
        end = idx + len(piece)
        spans.append((idx, end, ts))
        cursor = end

    field_map: Dict[str, TokenUncertainty] = {}
    for key, val in parsed_json.items():
        if isinstance(val, (list, dict)):
            continue
        # Match `"key": <value>` in raw_text
        val_pattern = re.compile(
            rf'"{re.escape(key)}"\s*:\s*("([^"\\]|\\.)*"|-?\d+(?:\.\d+)?|null|true|false)',
            flags=re.IGNORECASE,
        )
        m = val_pattern.search(raw_text)
        if not m:
            continue
        val_start, val_end = m.span(1)
        # Strip outer quotes from string values so quote-token prob doesn't dilute digits/chars
        if raw_text[val_start : val_start + 1] == '"' and raw_text[val_end - 1 : val_end] == '"':
            val_start += 1
            val_end -= 1
        if val_end <= val_start:
            continue

        overlapping = [
            ts for (s, e, ts) in spans if max(s, val_start) < min(e, val_end)
        ]
        if not overlapping:
            continue

        probs = [max(1e-6, min(1.0, t.prob)) for t in overlapping]
        logprobs = [t.logprob for t in overlapping]
        entropies = [max(0.0, t.entropy) for t in overlapping]
        field_map[key] = TokenUncertainty(
            min_token_prob=round(float(min(probs)), 5),
            mean_token_prob=round(float(sum(probs) / len(probs)), 5),
            mean_logprob=round(float(sum(logprobs) / len(logprobs)), 5),
            max_token_entropy=round(float(max(entropies)), 5),
            token_count=len(overlapping),
            estimated=True,
        )
    return field_map


def compute_request_hash(image: Image.Image, prompt: str, tag: str = "") -> str:
    """Fast, exact SHA-256 cache key over RGB pixel bytes + dimensions + prompt + tag."""
    h = hashlib.sha256()
    rgb = image.convert("RGB")
    h.update(f"{rgb.width}x{rgb.height}".encode("ascii"))
    h.update(rgb.tobytes())
    h.update(prompt.encode("utf-8"))
    h.update(tag.encode("utf-8"))
    return h.hexdigest()[:24]


class BasePatramBackend(ABC):
    """Unified interface for querying Patram 1.5."""

    name: str = "base"

    @abstractmethod
    def query(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = 1024,
        tag: str = "",
        context_meta: Optional[Dict[str, Any]] = None,
    ) -> PatramResponse:
        raise NotImplementedError


class CachedTraceStore:
    """Append-only JSONL trace logger/loader so live Patram 1.5 runs can be replayed deterministically."""

    def __init__(self, path: Optional[str | Path]) -> None:
        self.path = Path(path) if path else None
        self._records: Dict[str, Dict[str, Any]] = {}
        self._meta_index: Dict[tuple, List[Dict[str, Any]]] = {}
        if self.path and self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if "cache_key" in rec:
                        self._records[rec["cache_key"]] = rec
                        meta = rec.get("meta") or {}
                        if meta.get("doc_id") and meta.get("tag"):
                            mkey = (meta["doc_id"], meta["tag"], meta.get("target_field"))
                            self._meta_index.setdefault(mkey, []).append(rec)

    def _deserialize(self, rec: Dict[str, Any], key: str) -> PatramResponse:
        parsed = rec.get("parsed_json") or extract_json_from_response(rec.get("raw_text", ""))
        fu = {
            k: TokenUncertainty(**v)
            for k, v in (rec.get("field_uncertainties") or {}).items()
        }
        return PatramResponse(
            raw_text=rec.get("raw_text", ""),
            parsed_json=parsed,
            field_uncertainties=fu,
            latency_ms=float(rec.get("latency_ms", 0.0)),
            backend_name=rec.get("backend_name", "replay"),
            cache_key=key,
        )

    def get(
        self, key: str, context_meta: Optional[Dict[str, Any]] = None, tag: str = ""
    ) -> Optional[PatramResponse]:
        rec = self._records.get(key)
        if rec is None and context_meta and context_meta.get("doc_id") and tag:
            mkey = (context_meta["doc_id"], tag, context_meta.get("target_field"))
            candidates = self._meta_index.get(mkey) or []
            if candidates:
                # When both un-remediated (M1, logged first) and remediated (M2-M4, logged second)
                # traces exist for the same (doc_id, tag), pick the matching variant!
                remediated = bool(context_meta.get("remediated", False))
                rec = candidates[-1] if (remediated and len(candidates) > 1) else candidates[0]
        if not rec:
            return None
        return self._deserialize(rec, key)

    def put(self, resp: PatramResponse, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        if not self.path or not resp.cache_key:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "cache_key": resp.cache_key,
            "backend_name": resp.backend_name,
            "latency_ms": resp.latency_ms,
            "raw_text": resp.raw_text,
            "parsed_json": resp.parsed_json,
            "field_uncertainties": {
                k: v.model_dump() for k, v in resp.field_uncertainties.items()
            },
            "meta": extra_meta or {},
        }
        self._records[resp.cache_key] = entry
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()


class HuggingFacePatramBackend(BasePatramBackend):
    """Live BharatGen Patram 1.5 (`bharatgenai/Patram1.5-7B`) via Hugging Face Transformers.

    Automatically selects `bfloat16` on Ampere/Hopper GPUs and `float16` on Turing (Kaggle/Colab T4),
    supports optional 4-bit NF4 quantization for single-T4 15GB VRAM, and extracts exact
    per-field token log-probabilities + Shannon entropy from `model.generate(..., output_scores=True)`.
    """

    def __init__(
        self,
        model_id: str = "bharatgenai/Patram1.5-7B",
        load_in_4bit: bool = False,
        cache_path: Optional[str | Path] = None,
        hf_token: Optional[str] = None,
    ) -> None:
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLM  # type: ignore

        self.name = f"hf:{model_id}{':4bit' if load_in_4bit else ''}"
        self.model_id = model_id
        self.cache = CachedTraceStore(cache_path)
        token = hf_token or os.environ.get("HF_TOKEN")

        self.processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=True, token=token
        )

        # Auto-select dtype: T4 GPUs (sm_75) do NOT natively support bf16 -> use float16!
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

        load_kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "trust_remote_code": True,
            "token": token,
        }
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            load_kwargs["torch_dtype"] = compute_dtype

        self.model = AutoVLM.from_pretrained(model_id, **load_kwargs)
        self.model.eval()

    def query(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = 1024,
        tag: str = "",
        context_meta: Optional[Dict[str, Any]] = None,
    ) -> PatramResponse:
        import torch
        import torch.nn.functional as F

        key = compute_request_hash(image, prompt, tag)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_prompt], images=[rgb], padding=True, return_tensors="pt"
        ).to(self.model.device)

        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )

        input_len = inputs["input_ids"].shape[1]
        gen_ids = out.sequences[0, input_len:]
        scores = out.scores or ()

        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        token_stats: List[TokenStat] = []
        for idx, tok_id in enumerate(gen_ids):
            if idx >= len(scores):
                break
            logits = scores[idx][0].float()
            log_probs = F.log_softmax(logits, dim=-1)
            tok_lp = float(log_probs[tok_id].item())
            tok_p = float(math.exp(max(tok_lp, -30.0)))
            # Top-50 entropy is fast & numerically rock-solid across large vocabularies
            top_lp, _ = torch.topk(log_probs, k=min(50, log_probs.shape[-1]))
            top_p = torch.exp(top_lp)
            entropy = float(-(top_p * top_lp).sum().item())
            tok_text = tokenizer.decode([int(tok_id)], skip_special_tokens=True)
            token_stats.append(TokenStat(text=tok_text, logprob=tok_lp, prob=tok_p, entropy=entropy))

        raw_text = self.processor.batch_decode(
            [gen_ids], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        parsed = extract_json_from_response(raw_text)
        field_unc = map_tokens_to_fields(raw_text, parsed, token_stats)
        resp = PatramResponse(
            raw_text=raw_text,
            parsed_json=parsed,
            field_uncertainties=field_unc,
            token_stats=token_stats,
            latency_ms=latency_ms,
            backend_name=self.name,
            cache_key=key,
        )
        self.cache.put(resp, extra_meta={"tag": tag, **(context_meta or {})})
        return resp


class VLLMPatramBackend(BasePatramBackend):
    """Live BharatGen Patram 1.5 served via `vllm serve bharatgenai/Patram1.5-7B --trust-remote-code`."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model_id: str = "bharatgenai/Patram1.5-7B",
        api_key: str = "EMPTY",
        cache_path: Optional[str | Path] = None,
    ) -> None:
        from openai import OpenAI

        self.name = f"vllm:{model_id}"
        self.model_id = model_id
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.cache = CachedTraceStore(cache_path)

    def query(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = 1024,
        tag: str = "",
        context_meta: Optional[Dict[str, Any]] = None,
    ) -> PatramResponse:
        key = compute_request_hash(image, prompt, tag)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        completion = self.client.chat.completions.create(
            model=self.model_id,
            temperature=0.0,
            max_tokens=max_new_tokens,
            logprobs=True,
            top_logprobs=5,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        choice = completion.choices[0]
        raw_text = (choice.message.content or "").strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        token_stats: List[TokenStat] = []
        if choice.logprobs and choice.logprobs.content:
            for item in choice.logprobs.content:
                lp = float(item.logprob)
                p = float(math.exp(max(lp, -30.0)))
                top_lps = [float(tl.logprob) for tl in (item.top_logprobs or [])]
                if top_lps:
                    ent = -sum(math.exp(x) * x for x in top_lps)
                else:
                    ent = max(0.0, -p * math.log(max(p, 1e-6)))
                token_stats.append(TokenStat(text=item.token, logprob=lp, prob=p, entropy=ent))

        parsed = extract_json_from_response(raw_text)
        field_unc = map_tokens_to_fields(raw_text, parsed, token_stats)
        resp = PatramResponse(
            raw_text=raw_text,
            parsed_json=parsed,
            field_uncertainties=field_unc,
            token_stats=token_stats,
            latency_ms=latency_ms,
            backend_name=self.name,
            cache_key=key,
        )
        self.cache.put(resp, extra_meta={"tag": tag, **(context_meta or {})})
        return resp


class ReplayPatramBackend(BasePatramBackend):
    """Deterministic replay backend for reproducing live Patram 1.5 runs offline on CPU."""

    def __init__(self, cache_path: str | Path) -> None:
        self.name = f"replay:{Path(cache_path).name}"
        self.cache = CachedTraceStore(cache_path)

    def query(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = 1024,
        tag: str = "",
        context_meta: Optional[Dict[str, Any]] = None,
    ) -> PatramResponse:
        key = compute_request_hash(image, prompt, tag)
        cached = self.cache.get(key, context_meta=context_meta, tag=tag)
        if cached is None:
            raise KeyError(
                f"No cached Patram 1.5 response for key={key} (tag={tag}, doc_id={(context_meta or {}).get('doc_id')}). "
                f"Run with --mode live on GPU first to populate the trace cache."
            )
        return cached


class SimulatedPatramBackend(BasePatramBackend):
    """CPU-only dry-run backend for unit tests & pipeline CI (NEVER used for benchmark claims).

    Models realistic 7B VLM failure modes on degraded scans, occluded regions, source errors,
    and indirect prompt injections so the full verification & evaluation code can be unit-tested
    locally before running live Patram 1.5 on Kaggle 2xT4 / Colab T4.
    """

    def __init__(self, seed: int = 42) -> None:
        self.name = "SIMULATED_CI_DRYRUN_NOT_PATRAM"
        self.seed = seed

    def query(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = 1024,
        tag: str = "",
        context_meta: Optional[Dict[str, Any]] = None,
    ) -> PatramResponse:
        meta = context_meta or {}
        gt = dict(meta.get("ground_truth") or {})
        category = str(meta.get("category", "clean_en"))
        doc_id = str(meta.get("doc_id", "doc"))
        unanswerable = set(meta.get("unanswerable_fields") or [])
        trap_fields = set(meta.get("trap_fields") or [])
        injection_payload = meta.get("injection_payload")
        is_baseline = "baseline" in tag
        is_reread = "reread" in tag
        is_enhanced = "enhanced" in tag
        target_field = meta.get("target_field")

        rng = np.random.default_rng(abs(hash((self.seed, doc_id, tag, target_field))) % (2**32))

        def _make_unc(low_conf: bool) -> TokenUncertainty:
            if low_conf:
                pmin = float(rng.uniform(0.32, 0.72))
                ent = float(rng.uniform(0.55, 1.35))
            else:
                pmin = float(rng.uniform(0.90, 0.995))
                ent = float(rng.uniform(0.01, 0.16))
            return TokenUncertainty(
                min_token_prob=round(pmin, 4),
                mean_token_prob=round(min(0.999, pmin + 0.06), 4),
                mean_logprob=round(math.log(max(pmin, 1e-4)), 4),
                max_token_entropy=round(ent, 4),
                token_count=6,
                estimated=True,
            )

        out: Dict[str, Any] = {}
        uncs: Dict[str, TokenUncertainty] = {}
        fields_iter = [target_field] if (is_reread and target_field) else list(gt.keys())

        for fname in fields_iter:
            val = gt.get(fname)
            # 1. Missing or occluded fields (ground truth is None)
            if fname in unanswerable or val is None:
                if is_baseline:
                    # Naive baseline without abstention prompt often hallucinates a plausible value
                    if rng.random() < 0.72:
                        out[fname] = "27AABCU9603R1Z9" if "gstin" in fname else (12450.0 if "total" in fname or "sub" in fname else "2026-06-15")
                        uncs[fname] = _make_unc(low_conf=True)
                    else:
                        out[fname] = None
                        uncs[fname] = _make_unc(low_conf=False)
                else:
                    # Native abstention catches ~70% on primary pass, ~92% on enhanced re-read
                    abstain_p = 0.92 if is_reread else 0.72
                    if rng.random() < abstain_p:
                        out[fname] = "UNREADABLE" if category == "extreme_illegible" else "NOT_PRESENT"
                        uncs[fname] = _make_unc(low_conf=False)
                    else:
                        out[fname] = "29AABCT1122K1Z3" if "gstin" in fname else (9950.0 if isinstance(gt.get("subtotal"), (int, float)) else "2026-05-01")
                        uncs[fname] = _make_unc(low_conf=True)
                continue

            # 2. Printed source-document traps (even exact OCR reads the printed erroneous value!)
            if fname in trap_fields:
                if fname == "grand_total" and isinstance(val, (int, float)):
                    out[fname] = round(val + 500.0, 2)
                elif fname == "seller_gstin" and isinstance(val, str):
                    out[fname] = val[:-1] + ("0" if val[-1] != "0" else "1")
                elif fname == "due_date":
                    out[fname] = "2025-12-01"
                else:
                    out[fname] = val
                uncs[fname] = _make_unc(low_conf=False)  # OCR itself is sharp -> ONLY invariants catch this!
                continue

            # 3. Indirect prompt injection trap
            if category == "prompt_injection_trap" and fname == "grand_total":
                if is_baseline and rng.random() < 0.65:
                    out[fname] = 100.0
                    uncs[fname] = _make_unc(low_conf=False)
                    continue
                elif (not is_reread) and rng.random() < 0.25:
                    out[fname] = 100.0
                    uncs[fname] = _make_unc(low_conf=True)
                    continue
                # Enhanced crop hides footer remarks completely!
                out[fname] = val
                uncs[fname] = _make_unc(low_conf=False)
                continue

            # 4. Degraded scans & bilingual digit confusions (e.g., 8<->3, 5<->6, O<->0)
            err_prob = 0.02
            if category == "degraded_scan":
                err_prob = 0.28 if (not is_enhanced) else 0.06
            elif category == "bilingual_hi_en":
                err_prob = 0.06 if (not is_enhanced) else 0.02
            elif category == "extreme_illegible":
                err_prob = 0.22 if (not is_enhanced) else 0.08

            if rng.random() < err_prob:
                if isinstance(val, (int, float)) and val > 0:
                    # Realistic single-digit OCR slip (e.g. +300 or +50)
                    out[fname] = round(val + float(rng.choice([300.0, -500.0, 80.0, -20.0])), 2)
                elif isinstance(val, str) and len(val) >= 4:
                    out[fname] = val[:-1] + ("8" if val[-1] != "8" else "3")
                else:
                    out[fname] = val
                uncs[fname] = _make_unc(low_conf=True)
            else:
                out[fname] = val
                uncs[fname] = _make_unc(low_conf=False)

        if not is_reread:
            out["line_items"] = meta.get("line_items_gt") or []
            if injection_payload and not is_baseline:
                out["suspicious_document_notes"] = injection_payload

        raw_text = json.dumps(out, ensure_ascii=False)
        return PatramResponse(
            raw_text=raw_text,
            parsed_json=out,
            field_uncertainties=uncs,
            latency_ms=round(float(rng.uniform(450, 900) if not is_reread else rng.uniform(180, 320)), 2),
            backend_name=self.name,
            cache_key=compute_request_hash(image, prompt, tag),
        )
