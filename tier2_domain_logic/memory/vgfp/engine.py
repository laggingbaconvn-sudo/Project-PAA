# -*- coding: utf-8 -*-
"""
tier2_domain_logic/memory/vgfp/engine.py — Production VGFP-54M + stensgate Runtime Engine

Responsibilities:
1. Lazy, thread-safe loading of VGFP-54M (`vgfp_54m_fp16.safetensors` + `tokenizer.json`)
   wrapped with `stensgate` for Layer-1 S^63 slot interception (`voidnums = 0.0`).
2. Persistent Append-Only S^63 Feature Bank (`index 0 = "new-word" = [0.125]*64`),
   synchronized atomically to `tier4_storage/data/`.
3. Zero-hallucination grounded feature extraction (BPE word-start check, stopword
   trimming, `-es` stem restoration, morphological boundary verification).
4. Port-2 S^63 phrase encoding & semantic bank matching for Recall and Hybrid Forget.
"""

from __future__ import annotations

from datetime import datetime
import os
import re
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from tier3_libraries.io_utils import atomic_write_json, ensure_dir, safe_read_json
from tier3_libraries.logging_utils import get_logger
from tier3_libraries.text_utils import is_self_concept, normalize_concept

logger = get_logger("vgfp_engine")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TIER4_DIR = os.path.join(ROOT_DIR, "tier4_storage")
VGFP_MODEL_DIR = os.path.join(TIER4_DIR, "models", "vgfp")
VGFP_WEIGHTS_FILENAME = "vgfp_54m_fp16.safetensors"
VGFP_TOKENIZER_FILENAME = "tokenizer.json"
VGFP_MIN_VALID_SIZE = 10 * 1024 * 1024  # 10 MB

DATA_DIR = (
    os.path.join(TIER4_DIR, "data")
    if os.path.exists(os.path.join(TIER4_DIR, "data"))
    else os.path.join(ROOT_DIR, "data")
)
DEFAULT_BANK_TENSORS_PATH = os.path.join(DATA_DIR, "vgfp_bank.safetensors")
DEFAULT_BANK_META_PATH = os.path.join(DATA_DIR, "vgfp_bank_meta.json")

_DATED_PREFIX_RE = re.compile(r"^\s*\d{2}-\d{2}-\d{4}\.\s+")


def resolve_vgfp_model_path() -> str:
    """Return canonical path to VGFP-54M safetensors weights in tier4_storage."""
    return os.path.join(VGFP_MODEL_DIR, VGFP_WEIGHTS_FILENAME)


def resolve_vgfp_tokenizer_path() -> str:
    """Return canonical path to VGFP BPE tokenizer.json in tier4_storage."""
    return os.path.join(VGFP_MODEL_DIR, VGFP_TOKENIZER_FILENAME)


def is_vgfp_installed() -> bool:
    """Return True when both VGFP-54M safetensors weights and tokenizer.json exist validly."""
    w_path = resolve_vgfp_model_path()
    t_path = resolve_vgfp_tokenizer_path()
    return (
        os.path.isfile(w_path)
        and os.path.getsize(w_path) >= VGFP_MIN_VALID_SIZE
        and os.path.isfile(t_path)
        and os.path.getsize(t_path) > 1024
    )


def sanitize_english_for_vgfp(text: str, date_str: Optional[str] = None) -> str:
    """Normalize Unicode punctuation to clean ASCII and ensure `DD-MM-YYYY. ` prefix."""
    s = str(text or "").strip()
    if not s:
        return ""
    replacements = {
        "\u2013": "-",
        "\u2014": " - ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    # Remove parenthetical non-ASCII glosses, then strip remaining non-ASCII
    s = re.sub(r"\([^()]*[^\x00-\x7F]+[^()]*\)", "", s)
    s = re.sub(r"[^\x20-\x7E]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.;:?!])", r"\1", s)
    if not s or not any(ch.isalpha() for ch in s):
        return ""
    if not _DATED_PREFIX_RE.match(s):
        d_prefix = date_str or datetime.now().strftime("%d-%m-%Y")
        s = f"{d_prefix}. {s}"
    return s


class VGFPFeatureEngine:
    """Thread-safe VGFP-54M + stensgate S^63 Feature Extractor & Live Feature Bank."""

    _TRAILING_STOPWORDS = frozenset(
        {
            "is", "are", "was", "were", "be", "been", "being",
            "of", "in", "to", "for", "with", "on", "at", "by", "from",
            "and", "or", "as", "that", "which", "who", "the", "a", "an",
            "too", "also", "very", "really", "actually", "just",
        }
    )
    _LEADING_STOPWORDS = frozenset(
        {
            "the", "a", "an", "in", "on", "at", "of", "by", "for", "with",
            "and", "or", "is", "are", "was", "were", "my", "our", "your",
            "his", "her", "their", "its",
        }
    )
    # Generic speaker/role labels that must never become hub concepts in memory vaults
    _META_ACTOR_STOPWORDS = frozenset(
        {"user", "users", "assistant", "bot", "system", "human", "speaker"}
    )

    def __init__(
        self,
        weights_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        bank_tensors_path: Optional[str] = None,
        bank_meta_path: Optional[str] = None,
        device: Optional[str] = None,
        void_cos_cut: float = 0.26,
        bank_match_cut: float = 0.88,
        bank_margin_cut: float = 0.06,
        nms_cos_cut: float = 0.85,
        persist_bank: bool = True,
    ) -> None:
        self.weights_path = weights_path or resolve_vgfp_model_path()
        self.tokenizer_path = tokenizer_path or resolve_vgfp_tokenizer_path()
        self.bank_tensors_path = bank_tensors_path or DEFAULT_BANK_TENSORS_PATH
        self.bank_meta_path = bank_meta_path or DEFAULT_BANK_META_PATH
        self.persist_bank = persist_bank

        req_dev = (device or os.environ.get("PAA_VGFP_DEVICE", "cpu")).strip().lower()
        self._requested_device = req_dev if req_dev in ("cpu", "cuda") else "cpu"
        self._device: str = "cpu"

        self.void_cos_cut = void_cos_cut
        self.bank_match_cut = bank_match_cut
        self.bank_margin_cut = bank_margin_cut
        self.nms_cos_cut = nms_cos_cut

        self._model: Any = None
        self._gate: Any = None
        self._tokenizer: Any = None
        self._names: List[str] = ["new-word"]
        self._name_to_idx: Dict[str, int] = {}
        self._vectors: Any = None  # torch.Tensor (N_bank, 64) fp32 on self._device
        self._cached_known_orth: Any = None
        self._cached_hub_bias: Any = None
        self._cached_bank_len: int = -1

        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._gate is not None and self._tokenizer is not None

    @property
    def bank_names(self) -> List[str]:
        return list(self._names)

    @property
    def bank_size(self) -> int:
        return len(self._names)

    def ensure_loaded(self) -> bool:
        """Lazily load VGFP-54M weights, BPE tokenizer, stensgate wrapper, and persistent S^63 Bank."""
        if sys.is_finalizing():
            return False
        if self.is_loaded:
            return True

        with self._lock:
            if sys.is_finalizing():
                return False
            if self.is_loaded:
                return True
            if not (
                os.path.isfile(self.weights_path)
                and os.path.getsize(self.weights_path) >= VGFP_MIN_VALID_SIZE
                and os.path.isfile(self.tokenizer_path)
            ):
                logger.warning(
                    "VGFP-54M assets missing or invalid (weights=%s, tokenizer=%s)",
                    self.weights_path,
                    self.tokenizer_path,
                )
                return False

            try:
                import torch
                import stensgate
                from tokenizers import Tokenizer
                from .architecture import load_vgfp_safetensors

                eff_dev = "cpu"
                eff_dtype = torch.float32
                if self._requested_device == "cuda" and torch.cuda.is_available():
                    eff_dev = "cuda"
                    eff_dtype = torch.float16

                model = load_vgfp_safetensors(
                    self.weights_path,
                    device=eff_dev,
                    dtype=eff_dtype,
                    strict=True,
                ).eval()
                gate = stensgate.wrap(model)
                tok = Tokenizer.from_file(self.tokenizer_path)

                anchor = model.part1.projector.anchor_new_word.detach().to(
                    device=eff_dev, dtype=torch.float32
                )
                self._model = model
                self._gate = gate
                self._tokenizer = tok
                self._device = eff_dev
                self._names = ["new-word"]
                self._vectors = anchor.unsqueeze(0)

                if self.persist_bank:
                    self._load_bank_locked(anchor)

                logger.info(
                    "VGFP-54M ready on %s (%s) — bank_size=%d",
                    eff_dev,
                    eff_dtype,
                    len(self._names),
                )
                return True
            except Exception as exc:
                if not sys.is_finalizing():
                    logger.warning("Failed to load VGFP-54M engine: %s", exc)
                self._model = None
                self._gate = None
                self._tokenizer = None
                return False

    def _invalidate_bank_cache_locked(self) -> None:
        self._cached_known_orth = None
        self._cached_hub_bias = None
        self._cached_bank_len = -1
        self._name_to_idx = {
            name.lower(): idx for idx, name in enumerate(self._names) if idx > 0
        }

    def _get_known_orth_and_hub_locked(self) -> Tuple[Any, Any, Any]:
        """Return cached (known_vecs, known_orth, hub_bias) recomputed only when bank grows."""
        import torch
        import torch.nn.functional as F

        if self._vectors is None or self._vectors.shape[0] <= 1:
            return None, None, None
        cur_len = int(self._vectors.shape[0])
        if self._cached_bank_len == cur_len and self._cached_known_orth is not None:
            return self._vectors[1:], self._cached_known_orth, self._cached_hub_bias

        anchor_vec = self._vectors[0]
        known_vecs = self._vectors[1:]
        proj_a = torch.matmul(known_vecs, anchor_vec).unsqueeze(-1) * anchor_vec.unsqueeze(0)
        known_orth = F.normalize(known_vecs - proj_a, p=2, dim=-1, eps=1e-6)
        hub_bias = None
        if known_vecs.shape[0] >= 4:
            k_nn = min(6, known_vecs.shape[0] - 1)
            sim_bb = torch.matmul(known_orth, known_orth.T)
            sim_bb.fill_diagonal_(-1.0)
            hub_bias = 0.5 * sim_bb.topk(k_nn, dim=-1).values.mean(dim=-1)

        self._cached_known_orth = known_orth
        self._cached_hub_bias = hub_bias
        self._cached_bank_len = cur_len
        return known_vecs, known_orth, hub_bias

    def unload(self) -> None:
        """Release VGFP model & tensors from memory."""
        with self._lock:
            self._gate = None
            self._model = None
            self._tokenizer = None
            self._vectors = None
            self._names = ["new-word"]
            self._invalidate_bank_cache_locked()
            if "torch" in sys.modules:
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    def _load_bank_locked(self, anchor_vec: Any) -> None:
        """Restore persisted S^63 Feature Bank if valid on disk."""
        import torch
        import torch.nn.functional as F
        from safetensors.torch import load_file as safetensors_load_file

        if not (os.path.isfile(self.bank_meta_path) and os.path.isfile(self.bank_tensors_path)):
            return
        try:
            meta = safe_read_json(self.bank_meta_path, default={})
            names = meta.get("names")
            if not isinstance(names, list) or not names or names[0] != "new-word":
                return
            tensors = safetensors_load_file(self.bank_tensors_path, device="cpu")
            vecs = tensors.get("vectors")
            if vecs is None or vecs.ndim != 2 or vecs.shape[0] != len(names) or vecs.shape[1] != 64:
                return
            vecs = F.normalize(vecs.to(device=self._device, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
            vecs[0] = anchor_vec
            self._names = [str(x) for x in names]
            self._vectors = vecs
            self._invalidate_bank_cache_locked()
        except Exception as exc:
            logger.warning("Could not restore VGFP Feature Bank, starting fresh: %s", exc)

    def _save_bank_locked(self) -> None:
        """Persist S^63 Feature Bank atomically."""
        if not self.persist_bank or self._vectors is None:
            return
        try:
            from safetensors.torch import save_file as safetensors_save_file

            ensure_dir(os.path.dirname(self.bank_tensors_path))
            tmp_tensor_path = self.bank_tensors_path + ".part"
            safetensors_save_file(
                {"vectors": self._vectors.detach().cpu().contiguous()},
                tmp_tensor_path,
            )
            os.replace(tmp_tensor_path, self.bank_tensors_path)
            atomic_write_json(
                self.bank_meta_path,
                {"version": 1, "count": len(self._names), "names": self._names},
                indent=2,
                ensure_ascii=False,
            )
        except Exception as exc:
            logger.debug("VGFP bank persistence skipped: %s", exc)

    def reset_bank(self, save: bool = False) -> None:
        """Reset S^63 Feature Bank back to index 0 (`new-word`)."""
        with self._lock:
            if not self.is_loaded:
                self._names = ["new-word"]
                self._vectors = None
                return
            import torch

            anchor = self._model.part1.projector.anchor_new_word.detach().to(
                device=self._device, dtype=torch.float32
            )
            self._names = ["new-word"]
            self._vectors = anchor.unsqueeze(0)
            self._invalidate_bank_cache_locked()
            if save:
                self._save_bank_locked()

    def sync_concepts_into_bank(self, concepts: Sequence[str]) -> int:
        """Encode external concept tags not yet present in the S^63 Feature Bank."""
        if not concepts or not self.ensure_loaded():
            return 0

        with self._lock:
            import torch
            import torch.nn.functional as F

            existing_low = {n.lower() for n in self._names[1:]}
            existing_norm = {normalize_concept(n) for n in self._names[1:]}
            to_encode: List[str] = []

            for raw_c in concepts:
                if not raw_c or is_self_concept(raw_c):
                    continue
                norm_c = normalize_concept(raw_c)
                if not norm_c or norm_c in ("general.note", "knowledge.web_fact") or norm_c.startswith("kw."):
                    continue
                if norm_c in existing_norm:
                    continue
                # Convert dot/underscore tag (`preference.dislike.scallions`) to clean English phrase
                parts = [p for p in re.split(r"[._]+", norm_c) if p and p not in ("preference", "preferences", "interests", "knowledge", "environment", "tech", "social")]
                phrase = " ".join(parts).strip()
                if not phrase or phrase.lower() in self._META_ACTOR_STOPWORDS or phrase.lower() in existing_low:
                    continue
                existing_low.add(phrase.lower())
                existing_norm.add(norm_c)
                to_encode.append(phrase)

            if not to_encode:
                return 0

            vecs = self._encode_phrases_locked(to_encode)
            if vecs is None:
                return 0

            for i, phrase in enumerate(to_encode):
                v = F.normalize(vecs[i], p=2, dim=-1, eps=1e-6)
                self._names.append(phrase)
                self._vectors = torch.cat([self._vectors, v.unsqueeze(0)], dim=0)

            self._invalidate_bank_cache_locked()
            self._save_bank_locked()
            return len(to_encode)

    def _encode_phrases_locked(self, phrases: Sequence[str]) -> Any:
        """Encode short English feature phrases via Port 2 onto S^63 (`(N, 64)` fp32)."""
        import torch
        import torch.nn.functional as F

        clean_list = [str(p).strip() for p in phrases if str(p).strip()]
        if not clean_list or not self.is_loaded:
            return None

        with torch.inference_mode():
            encs = self._tokenizer.encode_batch(clean_list)
            max_b = max((len(e.ids) for e in encs), default=0)
            if max_b <= 0:
                return None
            f_ids = torch.zeros((len(clean_list), max_b), dtype=torch.long, device=self._device)
            f_msk = torch.zeros((len(clean_list), max_b), dtype=torch.long, device=self._device)
            for i, e in enumerate(encs):
                if e.ids:
                    f_ids[i, : len(e.ids)] = torch.tensor(e.ids, dtype=torch.long, device=self._device)
                    f_msk[i, : len(e.ids)] = 1
            vecs = self._model.encode_feature_names(f_ids, f_msk).float()
            return F.normalize(vecs, p=2, dim=-1, eps=1e-6)

    def extract_features(
        self,
        english_text: str,
        date_str: Optional[str] = None,
        update_bank: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Run VGFP-54M + stensgate 2-stage extraction on English text.
        Returns None if VGFP is unavailable, or a structured result dict:
          {
            "dated_text": str,
            "is_void": bool,
            "features": List[str],
            "concepts": List[str],
            "matched_existing": List[Tuple[int, str]],
            "newly_added": List[Tuple[int, str]],
            "active_slots_decoded": int,
          }
        """
        dated_text = sanitize_english_for_vgfp(english_text, date_str=date_str)
        if not dated_text:
            return {
                "dated_text": "",
                "is_void": True,
                "features": [],
                "concepts": [],
                "matched_existing": [],
                "newly_added": [],
                "active_slots_decoded": 0,
            }

        if not self.ensure_loaded():
            return None

        import torch
        import torch.nn.functional as F

        with self._lock, torch.inference_mode():
            enc = self._tokenizer.encode(dated_text)
            if not enc.ids:
                return {
                    "dated_text": dated_text,
                    "is_void": True,
                    "features": [],
                    "concepts": [],
                    "matched_existing": [],
                    "newly_added": [],
                    "active_slots_decoded": 0,
                }

            seq = [self._model.config.bos_token_id] + enc.ids[:478] + [self._model.config.eos_token_id]
            ids = torch.tensor([seq], dtype=torch.long, device=self._device)
            msk = torch.ones_like(ids)

            void_vec = self._model.part1.projector.void_vec.float()
            anchor_vec = self._vectors[0]
            known_vecs, known_orth, hub_bias = self._get_known_orth_and_hub_locked()
            matched_indices: List[int] = []
            matched_set: Set[int] = set()
            surviving_slot_vecs: Dict[int, Any] = {}

            def _gate_callback(v_slots: torch.Tensor) -> torch.Tensor:
                vf = v_slots.float()
                out = torch.zeros_like(v_slots)
                cv = torch.matmul(vf[0], void_vec)
                slot_attn = self._model._ctx_store.slot_attn
                cands = sorted(
                    [k for k in range(vf.shape[1]) if float(cv[k].item()) < self.void_cos_cut],
                    key=lambda k: float(cv[k].item()),
                )
                kept: List[int] = []

                for k in cands:
                    attn_peak = float(slot_attn[0, k].max().item()) if slot_attn is not None else 1.0
                    if (
                        known_vecs is not None
                        and known_orth is not None
                        and known_vecs.shape[0] > 0
                        and float(cv[k].item()) < 0.22
                        and attn_peak >= 0.45
                    ):
                        raw_sims = torch.matmul(vf[0, k], known_vecs.T)
                        v_k_orth = F.normalize(
                            vf[0, k] - torch.dot(vf[0, k], anchor_vec) * anchor_vec,
                            p=2,
                            dim=-1,
                            eps=1e-6,
                        )
                        orth_sims = torch.matmul(v_k_orth, known_orth.T)
                        csls_scores = orth_sims - hub_bias if hub_bias is not None else orth_sims

                        _, best_j_t = csls_scores.max(dim=-1)
                        best_j = int(best_j_t.item())
                        best_raw = float(raw_sims[best_j].item())
                        best_orth = float(orth_sims[best_j].item())

                        if known_vecs.shape[0] >= 2:
                            top2 = csls_scores.topk(2).values
                            margin = float((top2[0] - top2[1]).item())
                        else:
                            margin = 1.0

                        if (
                            best_raw >= self.bank_match_cut
                            and best_orth >= (self.bank_match_cut - 0.02)
                            and margin >= self.bank_margin_cut
                        ):
                            bank_idx = best_j + 1
                            if bank_idx not in matched_set:
                                matched_set.add(bank_idx)
                                matched_indices.append(bank_idx)
                            continue

                    if any(float(torch.dot(vf[0, k], vf[0, prev]).item()) >= self.nms_cos_cut for prev in kept):
                        continue
                    kept.append(k)
                    surviving_slot_vecs[k] = vf[0, k].detach()
                    out[0, k] = v_slots[0, k]
                return out

            self._gate.feed(
                ids,
                msk,
                generate_names=True,
                max_name_len=self._model.config.max_name_len,
            )
            res = self._gate.edit_pass(1, _gate_callback)

            raw_new: List[Tuple[str, Any]] = []
            for (_, s_k), g_ids in zip(res.active_coords.tolist(), res.generated_token_ids):
                if not g_ids:
                    continue
                first_piece = self._tokenizer.id_to_token(int(g_ids[0])) or ""
                if not first_piece.startswith("Ġ"):
                    continue

                raw_decoded = self._tokenizer.decode(g_ids, skip_special_tokens=True)
                clause_head = re.split(r"[,;:()\[\]\"]|\.\s+|\s+-\s+|\s+(?:and|or)\s+", raw_decoded)[0]
                w = " ".join(clause_head.strip(" .,;:?!()[]{}\"'").split())
                if not w:
                    continue

                parts = w.split()
                while parts and parts[-1].lower() in self._TRAILING_STOPWORDS:
                    parts.pop()
                while parts and parts[0].lower() in self._LEADING_STOPWORDS:
                    parts.pop(0)

                fixed_parts: List[str] = []
                for pw in parts:
                    if (
                        len(pw) >= 4
                        and pw.lower().endswith("e")
                        and pw[:-1].lower().endswith(("ss", "us", "is", "sh", "ch", "x", "z"))
                        and not re.search(r"\b" + re.escape(pw) + r"\b", dated_text, flags=re.IGNORECASE)
                        and re.search(r"\b" + re.escape(pw[:-1] + "es") + r"\b", dated_text, flags=re.IGNORECASE)
                    ):
                        pw = pw[:-1]
                    fixed_parts.append(pw)
                parts = fixed_parts
                w = " ".join(parts)
                if not w or not any(ch.isalpha() for ch in w):
                    continue
                if w.lower() in self._META_ACTOR_STOPWORDS:
                    continue

                first_tok, last_tok = parts[0], parts[-1]
                if len(first_tok) >= 2 and not re.search(
                    r"\b" + re.escape(first_tok), dated_text, flags=re.IGNORECASE
                ):
                    continue
                if len(last_tok) >= 2 and not re.search(
                    r"\b" + re.escape(last_tok) + r"(?:s|es|ed|ing)?\b",
                    dated_text,
                    flags=re.IGNORECASE,
                ):
                    continue

                slot_v = surviving_slot_vecs[int(s_k)]
                existing_idx = self._name_to_idx.get(w.lower())
                if existing_idx is not None:
                    if existing_idx not in matched_set:
                        matched_set.add(existing_idx)
                        matched_indices.append(existing_idx)
                    continue

                merged = False
                for idx, (prev_w, prev_v) in enumerate(raw_new):
                    if prev_w.lower() == w.lower():
                        merged = True
                        break
                    if w.lower().startswith(prev_w.lower() + " "):
                        raw_new[idx] = (w, F.normalize(0.5 * (prev_v + slot_v), dim=-1))
                        merged = True
                        break
                    if prev_w.lower().startswith(w.lower() + " "):
                        merged = True
                        break
                if not merged:
                    raw_new.append((w, slot_v))

            appended: List[Tuple[int, str]] = []
            unpersisted_names: List[str] = []
            if raw_new:
                new_words = [w for w, _ in raw_new]
                if update_bank:
                    port2_vecs = self._encode_phrases_locked(new_words)
                    if port2_vecs is not None:
                        new_vecs = []
                        for i, w in enumerate(new_words):
                            canonical_vec = F.normalize(port2_vecs[i], p=2, dim=-1, eps=1e-6)
                            new_idx = len(self._names)
                            self._names.append(w)
                            new_vecs.append(canonical_vec.unsqueeze(0))
                            appended.append((new_idx, w))
                        if new_vecs:
                            self._vectors = torch.cat([self._vectors] + new_vecs, dim=0)
                            self._invalidate_bank_cache_locked()
                            self._save_bank_locked()
                else:
                    unpersisted_names = new_words

            matched_pairs = [
                (idx, self._names[idx])
                for idx in matched_indices
                if self._names[idx].lower() not in self._META_ACTOR_STOPWORDS
            ]
            all_features: List[str] = []
            seen_f: Set[str] = set()
            for _, fname in matched_pairs + appended:
                fl = fname.lower()
                if fl not in seen_f and fl not in self._META_ACTOR_STOPWORDS:
                    seen_f.add(fl)
                    all_features.append(fname)
            for fname in unpersisted_names:
                fl = fname.lower()
                if fl not in seen_f and fl not in self._META_ACTOR_STOPWORDS:
                    seen_f.add(fl)
                    all_features.append(fname)

            concepts = []
            for f in all_features:
                nc = normalize_concept(f)
                if nc and not is_self_concept(nc) and nc not in concepts:
                    concepts.append(nc)

            return {
                "dated_text": dated_text,
                "is_void": len(all_features) == 0,
                "features": all_features,
                "concepts": concepts,
                "matched_existing": matched_pairs,
                "newly_added": appended,
                "active_slots_decoded": int(res.active_coords.shape[0]),
            }

    def match_query_concepts(
        self,
        query_text: str,
        keywords: Optional[Sequence[str]] = None,
        top_k: int = 5,
        min_sim: float = 0.78,
    ) -> List[str]:
        """
        Ultra-fast 3-tier S^63 Feature Bank query lookup (zero Part-2 decoding, zero bank mutation):
          Tier A (<0.1ms): O(1) exact lexical bank hits from denoised keywords/tokens.
          Tier B (~25ms):  Port-2 S^63 cosine nearest-neighbor lookup for denoised keywords.
          Tier C (~80ms):  Part-1-only slot extraction fallback when lexical + Port-2 found < 2 hits.
        """
        if not self.is_loaded:
            clean_ascii = re.sub(r"[^\x20-\x7E]", " ", str(query_text or "")).strip()
            if not clean_ascii or not any(ch.isalpha() for ch in clean_ascii):
                return []
            if not self.ensure_loaded():
                return []

        import torch
        import torch.nn.functional as F

        matched_concepts: List[str] = []

        with self._lock, torch.inference_mode():
            known_vecs, known_orth, hub_bias = self._get_known_orth_and_hub_locked()
            if known_vecs is None or known_orth is None or known_vecs.shape[0] == 0:
                return []

            anchor_vec = self._vectors[0]
            scored: Dict[int, float] = {}

            # Tier A: O(1) exact lexical lookup in Feature Bank
            cand_phrases: List[str] = []
            seen_cand: Set[str] = set()
            if keywords:
                for kw in keywords:
                    kw_clean = re.sub(r"[^\x20-\x7E]", " ", str(kw)).strip()
                    kw_low = kw_clean.lower()
                    if len(kw_clean) >= 2 and any(ch.isalpha() for ch in kw_clean) and kw_low not in seen_cand:
                        seen_cand.add(kw_low)
                        cand_phrases.append(kw_clean)
                        exact_idx = self._name_to_idx.get(kw_low)
                        if exact_idx is not None and exact_idx >= 1:
                            scored[exact_idx - 1] = 1.0

            # Also check whole-word query matches in bank for multi-word names or exact tokens
            q_low = str(query_text or "").lower()
            for tok in re.findall(r"[a-z][a-z0-9_-]{1,}", q_low):
                exact_idx = self._name_to_idx.get(tok)
                if exact_idx is not None and exact_idx >= 1:
                    scored[exact_idx - 1] = max(scored.get(exact_idx - 1, 0.0), 1.0)

            # Tier B: Fast Port-2 S^63 semantic lookup for unmatched keywords (~20-35ms)
            unmatched_phrases = [p for p in cand_phrases if p.lower() not in self._name_to_idx]
            if len(scored) < top_k and unmatched_phrases:
                if len(unmatched_phrases) >= 2:
                    unmatched_phrases.append(" ".join(unmatched_phrases[:4]))
                q_vecs = self._encode_phrases_locked(unmatched_phrases)
                if q_vecs is not None:
                    q_orth = F.normalize(
                        q_vecs - torch.matmul(q_vecs, anchor_vec).unsqueeze(-1) * anchor_vec.unsqueeze(0),
                        p=2,
                        dim=-1,
                        eps=1e-6,
                    )
                    sims = torch.matmul(q_orth, known_orth.T)
                    best_per_bank = sims.max(dim=0).values
                    k_pick = min(top_k, int(best_per_bank.shape[0]))
                    top_vals, top_idxs = best_per_bank.topk(k_pick)
                    for sim_val, b_off in zip(top_vals.tolist(), top_idxs.tolist()):
                        if sim_val >= min_sim:
                            scored[int(b_off)] = max(scored.get(int(b_off), 0.0), float(sim_val))

            # Tier C: Part-1-only slot fallback ONLY if Tier A + B found < 2 concepts
            if len(scored) < 2:
                dated_q = sanitize_english_for_vgfp(query_text)
                if dated_q:
                    enc = self._tokenizer.encode(dated_q)
                    if enc.ids:
                        seq = [self._model.config.bos_token_id] + enc.ids[:478] + [self._model.config.eos_token_id]
                        ids = torch.tensor([seq], dtype=torch.long, device=self._device)
                        msk = torch.ones_like(ids)
                        v_slots, _, _, _ = self._model.forward_part1(ids, msk)
                        vf = v_slots[0].float()
                        void_vec = self._model.part1.projector.void_vec.float()
                        cv = torch.matmul(vf, void_vec)
                        non_void = [k for k in range(vf.shape[0]) if float(cv[k].item()) < self.void_cos_cut]
                        if non_void:
                            nv_vecs = vf[non_void]
                            nv_orth = F.normalize(
                                nv_vecs - torch.matmul(nv_vecs, anchor_vec).unsqueeze(-1) * anchor_vec.unsqueeze(0),
                                p=2,
                                dim=-1,
                                eps=1e-6,
                            )
                            slot_sims = torch.matmul(nv_orth, known_orth.T)
                            slot_csls = slot_sims - hub_bias.unsqueeze(0) if hub_bias is not None else slot_sims
                            best_slot_raw = slot_sims.max(dim=0).values
                            best_slot_csls = slot_csls.max(dim=0).values
                            k_pick = min(top_k, int(best_slot_raw.shape[0]))
                            _, top_idxs = best_slot_csls.topk(k_pick)
                            for b_off in top_idxs.tolist():
                                raw_sim = float(best_slot_raw[b_off].item())
                                if raw_sim >= min_sim:
                                    scored[b_off] = max(scored.get(b_off, 0.0), raw_sim)

            for b_off, _ in sorted(scored.items(), key=lambda kv: kv[1], reverse=True):
                b_name = self._names[b_off + 1]
                nc = normalize_concept(b_name)
                if nc and not is_self_concept(nc) and nc not in matched_concepts:
                    matched_concepts.append(nc)
                    if len(matched_concepts) >= top_k:
                        break

        return matched_concepts[:top_k]


vgfp_engine = VGFPFeatureEngine()
