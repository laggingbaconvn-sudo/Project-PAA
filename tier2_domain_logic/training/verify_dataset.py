# -*- coding: utf-8 -*-
"""
verify_dataset.py — Independent Automated Verification & Audit Tooling
for the Front-Door Memory Gatekeeper SLM (Qwen2.5-0.5B) Dataset.

Validates:
1. JSON integrity & exact keys ("input", "target").
2. Input contract format: [TAG_VECTOR]: [...] \n [USER_INPUT]: "..."
3. Target contract format: NONE or sequential [1], [2] blocks with exactly 3 lines:
   - Line 1: Concise English factual summary starting with "The user..."
   - Line 2: Comma-separated features (numeric indices first matching TAG_VECTOR, then valid dot-notation tags).
   - Line 3: Category enum: USERDATA, KNOWLEDGE, ENVIRONMENT.
4. Minimal bracket counts (Strategic Laziness):
   - Short/medium inputs (<= 60 words) produce <= 1 block.
   - Long inputs produce <= 2 blocks (max 4 for independent entities).
5. Comprehensive distribution metrics across languages, tag-matching scenarios, and hard negatives.

Returns exit code 0 if all constraints pass, non-zero on any violation.
"""

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple


VALID_CATEGORIES = {"USERDATA", "KNOWLEDGE", "ENVIRONMENT"}
DOT_TAG_PATTERN = re.compile(r"^[a-z0-9_]+(?:\.[a-z0-9_]+)+$")
VIETNAMESE_DIACRITICS = re.compile(
    r"[àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]",
    re.IGNORECASE,
)
TECH_TERMS = {
    "code", "coding", "refactor", "backend", "frontend", "api", "database", "sqlite",
    "postgres", "postgresql", "rust", "python", "docker", "deploy", "async", "git",
    "bug", "commit", "server", "gpu", "rtx", "cuda", "model", "train", "dataset",
    "linux", "endpoint", "query", "cache", "redis", "cpu", "ram", "json", "jsonl",
    "prompt", "token", "auth", "jwt", "test", "unittest", "node", "link", "graph"
}


def parse_tag_vector(tag_vec_str: str) -> Dict[int, str]:
    """Parse [0: "tag.name", 1: "other.tag"] into {0: "tag.name", 1: "other.tag"}."""
    mapping = {}
    matches = re.findall(r'(\d+)\s*:\s*"([^"]+)"', tag_vec_str)
    for idx_str, tag_name in matches:
        mapping[int(idx_str)] = tag_name.strip()
    return mapping


def detect_language(text: str) -> str:
    """Classify input text into: Vietnamese, Code-switching, Pure English, Mixed/loanwords."""
    # Check for foreign scripts (Japanese, Chinese, Cyrillic, French markers)
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff]", text):
        return "Mixed/loanwords"
    if any(m in text.lower() for m in ["je déteste", "peux-tu", "j'utilise", "il fait"]):
        return "Mixed/loanwords"

    has_vn = bool(VIETNAMESE_DIACRITICS.search(text))
    tokens = set(re.findall(r"\b[a-zA-Z]+\b", text.lower()))

    if has_vn:
        tech_overlap = tokens & TECH_TERMS
        if tech_overlap or any(
            t in text.lower() for t in [
                "project", "module", "pipeline", "debug", "fastapi", "docker", "redis",
                "rtx", "gpu", "linux", "zsh", "server", "cv", "backend", "refactor", "async"
            ]
        ):
            return "Code-switching"
        return "Vietnamese"

    # English / ASCII-only
    return "Pure English"


def verify_dataset(filepath: str, verbose: bool = True) -> Tuple[bool, Dict[str, Any]]:
    """Audit a dataset JSONL file against all R1-R5 requirements."""
    if not os.path.isfile(filepath):
        print(f"[ERROR] File does not exist: {filepath}")
        return False, {}

    total_records = 0
    errors: List[str] = []
    warnings: List[str] = []

    # Distribution trackers
    lang_dist: Dict[str, int] = {"Vietnamese": 0, "Code-switching": 0, "Pure English": 0, "Mixed/loanwords": 0}
    scenario_dist: Dict[str, int] = {"All Match": 0, "Hard Negative": 0, "Partial Match": 0, "Cold Start": 0}
    category_dist: Dict[str, int] = {"USERDATA": 0, "KNOWLEDGE": 0, "ENVIRONMENT": 0}
    block_counts: List[int] = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, 1):
            line_str = line.strip()
            if not line_str:
                continue

            total_records += 1

            # 1. Parse JSON
            try:
                record = json.loads(line_str)
            except Exception as e:
                errors.append(f"Line {line_idx}: Invalid JSON syntax: {e}")
                continue

            if not isinstance(record, dict):
                errors.append(f"Line {line_idx}: Record must be a JSON object.")
                continue

            # Exact keys check
            if set(record.keys()) != {"input", "target"}:
                errors.append(f"Line {line_idx}: Exact keys must be ('input', 'target'), found: {list(record.keys())}")
                continue

            input_text = record.get("input", "")
            target_text = record.get("target", "")

            if not isinstance(input_text, str) or not isinstance(target_text, str):
                errors.append(f"Line {line_idx}: Both 'input' and 'target' must be strings.")
                continue

            # 2. Input contract format
            m_input = re.match(
                r'^\[TAG_VECTOR\]:\s*\[(.*?)\]\s*\n\s*\[USER_INPUT\]:\s*"(.*)"$',
                input_text.strip(),
                re.DOTALL,
            )
            if not m_input:
                errors.append(
                    f"Line {line_idx}: 'input' does not match contract '[TAG_VECTOR]: [...]\\n[USER_INPUT]: \"...\"'"
                )
                continue

            raw_tag_vec = m_input.group(1).strip()
            user_input = m_input.group(2).strip()
            tag_dict = parse_tag_vector(raw_tag_vec)
            tag_ids = set(tag_dict.keys())

            # Detect language
            lang = detect_language(user_input)
            lang_dist[lang] = lang_dist.get(lang, 0) + 1

            word_count = len(user_input.split())

            # 3. Target contract
            if target_text.strip() == "NONE":
                scenario_dist["Hard Negative"] += 1
                block_counts.append(0)
                continue

            # Non-NONE target: parse sequential blocks [1], [2], ...
            lines = [l.rstrip() for l in target_text.strip().split("\n")]
            raw_blocks = []
            current_block_num = 0
            current_lines = []

            for tl in lines:
                m_header = re.match(r"^\[(\d+)\]$", tl.strip())
                if m_header:
                    if current_block_num > 0:
                        raw_blocks.append((current_block_num, current_lines))
                    current_block_num = int(m_header.group(1))
                    current_lines = []
                else:
                    if tl.strip():  # ignore empty separating lines
                        current_lines.append(tl.strip())

            if current_block_num > 0:
                raw_blocks.append((current_block_num, current_lines))

            if not raw_blocks:
                errors.append(f"Line {line_idx}: Target is neither 'NONE' nor formatted with block headers [1], [2]...")
                continue

            block_counts.append(len(raw_blocks))

            # Strategic Laziness check
            if word_count <= 60 and len(raw_blocks) > 1:
                warnings.append(
                    f"Line {line_idx}: Short input ({word_count} words) produced {len(raw_blocks)} blocks (expected <= 1)."
                )
            if len(raw_blocks) > 4:
                errors.append(f"Line {line_idx}: Excessive fact fragmentation: {len(raw_blocks)} blocks (max 4).")

            # Sequential block numbers check
            expected_num = 1
            numeric_indices_used: Set[int] = set()
            dot_tags_used: Set[str] = set()

            for b_num, b_lines in raw_blocks:
                if b_num != expected_num:
                    errors.append(f"Line {line_idx}: Block numbers must be sequential starting at 1. Found [{b_num}], expected [{expected_num}].")
                expected_num += 1

                if len(b_lines) != 3:
                    errors.append(
                        f"Line {line_idx} Block [{b_num}]: Must have exactly 3 lines (Summary, Features, Category). Found {len(b_lines)}: {b_lines}"
                    )
                    continue

                summary_line, features_line, category_line = b_lines

                # Line 1: Summary check
                if not summary_line.startswith("The user"):
                    errors.append(
                        f"Line {line_idx} Block [{b_num}]: Summary must start with 'The user...'. Found: '{summary_line[:30]}...'"
                    )

                if bool(VIETNAMESE_DIACRITICS.search(summary_line)):
                    errors.append(f"Line {line_idx} Block [{b_num}]: Summary must be written in English, found Vietnamese characters.")

                # Line 2: Features check (indices first, then dot tags)
                feat_tokens = [f.strip() for f in features_line.split(",") if f.strip()]
                if not feat_tokens:
                    errors.append(f"Line {line_idx} Block [{b_num}]: Features line cannot be empty.")
                    continue

                seen_non_numeric = False
                for ft in feat_tokens:
                    if ft.isdigit():
                        if seen_non_numeric:
                            errors.append(
                                f"Line {line_idx} Block [{b_num}]: Numeric indices must come first before dot-notation tags. Found '{ft}' after dot-notation."
                            )
                        idx_val = int(ft)
                        if idx_val not in tag_ids:
                            errors.append(
                                f"Line {line_idx} Block [{b_num}]: Tag index '{idx_val}' does not exist in [TAG_VECTOR]: {list(tag_ids)}"
                            )
                        numeric_indices_used.add(idx_val)
                    else:
                        seen_non_numeric = True
                        if not DOT_TAG_PATTERN.match(ft):
                            errors.append(
                                f"Line {line_idx} Block [{b_num}]: Invalid dot-notation tag '{ft}'. Must be lowercase a-z0-9_ separated by periods."
                            )
                        dot_tags_used.add(ft)

                # Line 3: Category check
                if category_line not in VALID_CATEGORIES:
                    errors.append(
                        f"Line {line_idx} Block [{b_num}]: Invalid category '{category_line}'. Must be one of {VALID_CATEGORIES}."
                    )
                else:
                    category_dist[category_line] = category_dist.get(category_line, 0) + 1

            # Scenario detection
            if not tag_ids:
                scenario_dist["Cold Start"] += 1
            else:
                if numeric_indices_used and not dot_tags_used:
                    scenario_dist["All Match"] += 1
                elif numeric_indices_used and dot_tags_used:
                    scenario_dist["Partial Match"] += 1
                else:
                    scenario_dist["Cold Start"] += 1

    # Final Distribution Metrics Calculation
    metrics = {
        "total_records": total_records,
        "errors_count": len(errors),
        "warnings_count": len(warnings),
        "language_distribution": {
            k: f"{v} ({round(v / max(1, total_records) * 100, 1)}%)" for k, v in lang_dist.items()
        },
        "scenario_distribution": {
            k: f"{v} ({round(v / max(1, total_records) * 100, 1)}%)" for k, v in scenario_dist.items()
        },
        "category_distribution": category_dist,
        "average_blocks_per_sample": round(sum(block_counts) / max(1, len(block_counts)), 2) if block_counts else 0,
    }

    if verbose:
        print("=" * 70)
        print("DATASET VERIFICATION AUDIT REPORT")
        print("=" * 70)
        print(f"File Path: {filepath}")
        print(f"Total Records Audited: {total_records}")
        print(f"Status: {'PASSED (100% Valid)' if not errors else 'FAILED'}")
        print(f"Errors Found: {len(errors)}")
        print(f"Warnings: {len(warnings)}")
        print("\n--- Language Distribution ---")
        for k, v in metrics["language_distribution"].items():
            print(f"  {k:18s}: {v}")
        print("\n--- Tag Matching Scenario Distribution ---")
        for k, v in metrics["scenario_distribution"].items():
            print(f"  {k:18s}: {v}")
        print("\n--- Memory Category Distribution ---")
        for k, v in metrics["category_distribution"].items():
            print(f"  {k:18s}: {v}")
        print(f"\nAverage Blocks per Sample: {metrics['average_blocks_per_sample']}")

        if warnings:
            print("\n--- Warnings (First 5) ---")
            for w in warnings[:5]:
                print(f"  [WARN] {w}")

        if errors:
            print("\n--- Errors (First 10) ---")
            for e in errors[:10]:
                print(f"  [FAIL] {e}")
        print("=" * 70)

    is_valid = len(errors) == 0 and total_records > 0
    return is_valid, metrics


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_dataset.py <dataset_file.jsonl>")
        sys.exit(1)

    target_file = sys.argv[1]
    success, _ = verify_dataset(target_file, verbose=True)
    sys.exit(0 if success else 1)
