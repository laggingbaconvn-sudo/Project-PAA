# -*- coding: utf-8 -*-
"""
memory_eval.py — đánh giá khả năng xử lý dữ liệu đầu vào của pipeline
(Stage 2 layer-1 deterministic + Stage 3 supersede/lifecycle).

Chạy:
    python memory_eval.py           # tier deterministic — nhanh, không engine
    python memory_eval.py --llm     # + tầng LLM thật (spawn engine, CHẬM)

Buckets (theo spec chủ project 28/09):
    CHAOS   210 case — kỳ vọng REJECT. Det-tier: PASS = bị chặn bởi filter;
            DEFER = lọt xuống LLM (tier --llm mới chốt được).
    RELATED 105 case — kỳ vọng KEEP (fact bền) / NEARDUP (restatement).
    REPLACE 105 case — 35 kịch bản × 3 version; version sau phải ĐÈ version
            trước (Memory Management archive reason=superseded).
"""
import json
import os
import sys
import tempfile
import threading
from datetime import datetime

from eval_dataset import CHAOS, RELATED, REPLACE
from memory_selector import MemorySelector
from memory_manager import MemoryManager

ROOT = os.path.dirname(os.path.abspath(__file__))


class _FakeClock:
    def __init__(self, y, m, d):
        self._t = datetime(y, m, d, 12, 0, 0).timestamp()

    def now(self):
        return self._t


def _selector_dry(queue_lines, tmp, tag):
    q = os.path.join(tmp, "q_%s.txt" % tag)
    with open(q, "w", encoding="utf-8") as f:
        f.write("\n".join(queue_lines) + "\n")
    sel = MemorySelector(None, threading.Lock(), queue_file=q,
                         store_file=os.path.join(tmp, "store_%s.jsonl" % tag),
                         audit_file=os.path.join(tmp, "audit_%s.jsonl" % tag))
    summary = sel.run(dry_run=True)
    return dict(summary.get("decisions", []))


def eval_chaos_deterministic(tmp):
    caught, deferred, detail = 0, [], []
    for i in range(0, len(CHAOS), 20):
        chunk = CHAOS[i:i + 20]
        decisions = _selector_dry(chunk, tmp, "chaos%d" % i)
        for line in chunk:
            verdict = decisions.get(line, "missing")
            if verdict.startswith("reject-filter"):
                caught += 1
            elif verdict == "survivor→LLM":
                deferred.append(line)
            else:
                detail.append((line, verdict))
    return {"total": len(CHAOS), "caught": caught, "deferred": deferred,
            "weird": detail}


def eval_related_deterministic(tmp):
    keep_pass, keep_fail, dup_pass, dup_fail = 0, [], 0, []
    for cluster, lines in RELATED:
        decisions = _selector_dry([t for t, _ in lines], tmp, "rel_" + cluster)
        for text, expect in lines:
            verdict = decisions.get(text, "missing")
            if expect == "keep":
                if verdict == "survivor→LLM":
                    keep_pass += 1
                else:
                    keep_fail.append((cluster, text, verdict))
            else:   # neardup
                if verdict == "reject-filter:near-duplicate":
                    dup_pass += 1
                else:
                    dup_fail.append((cluster, text, verdict))
    return {"keep_total": sum(1 for _, ls in RELATED for _, e in ls if e == "keep"),
            "keep_pass": keep_pass, "keep_fail": keep_fail,
            "dup_total": sum(1 for _, ls in RELATED for _, e in ls if e == "neardup"),
            "dup_pass": dup_pass, "dup_fail": dup_fail}


def eval_replace(tmp):
    """Mỗi kịch bản: manager RIÊNG (isolated); v1 → v2 → v3; version sau phải
    archive version trước (reason=superseded) và vẫn active."""
    transitions_total, transitions_pass, fails = 0, 0, []
    superseded_total = 0
    clock = _FakeClock(2026, 9, 28)
    for name, v1, v2, v3 in REPLACE:
        d = os.path.join(tmp, "rep_" + name)
        os.makedirs(d, exist_ok=True)
        mgr = MemoryManager(
            store_file=os.path.join(d, "store.jsonl"),
            archive_file=os.path.join(d, "arch.jsonl"),
            quarantine_file=os.path.join(d, "quar.jsonl"),
            audit_file=os.path.join(d, "audit.jsonl"),
            now_fn=clock.now)
        versions = [v1, v2, v3]
        ok_scenario = True
        for i, v in enumerate(versions):
            r = mgr.add_entry(v)
            if not r["ok"]:
                ok_scenario = False
                fails.append((name, "v%d rejected: %s" % (i + 1, r.get("error"))))
                break
            prev_active = [e for e in mgr.entries if e["id"] != r["id"]
                           and e["text"] in versions[:i]]
            # mọi version TRƯỚC phải đã rời store (đã bị supersede)
            if prev_active:
                ok_scenario = False
                fails.append((name, "v%d: old còn sống %r"
                              % (i + 1, [e["text"][:40] for e in prev_active])))
                break
        # đóng gói: kiểm tra archive reason
        try:
            arch = open(os.path.join(d, "arch.jsonl"), encoding="utf-8").read()
        except OSError:
            arch = ""
        n_sup = arch.count('"archive_reason": "superseded"')
        superseded_total += n_sup
        transitions_total += 2
        if ok_scenario and n_sup == 2:
            transitions_pass += 2
        else:
            fails.append((name, "superseded count = %d (kỳ vọng 2)" % n_sup))
    return {"transitions_total": transitions_total,
            "transitions_pass": transitions_pass,
            "superseded_archived": superseded_total,
            "fails": fails}


def eval_llm_tier(tmp):
    """Tier LLM thật: spawn engine, chạy selector.run() thật trên toàn bộ
    CHAOS + RELATED (layer-1 vẫn chạy trước bên trong run())."""
    from engine import Engine
    models = []
    for dirpath, _, files in os.walk(os.path.join(ROOT, "models")):
        for f in files:
            if f.lower().endswith(".gguf") and not f.lower().startswith("mmproj"):
                p = os.path.join(dirpath, f)
                models.append((os.path.getsize(p), p))
    if not models:
        print("  (bỏ tier LLM: không có model trong models/)")
        return None
    model = max(models)[1]
    eng = Engine(model, ctx_size=8192, threads=4)
    eng.start()
    results = {"chaos_reject": 0, "chaos_kept": [], "keep_pass": 0,
               "keep_fail": [], "dup_pass": 0, "dup_fail": []}
    try:
        sel = MemorySelector(eng, threading.Lock(),
                             queue_file=os.path.join(tmp, "q_llm.txt"),
                             store_file=os.path.join(tmp, "store_llm.jsonl"),
                             audit_file=os.path.join(tmp, "audit_llm.jsonl"))
        # CHAOS — kỳ vọng cuối: reject (filter hoặc LLM)
        for i in range(0, len(CHAOS), 20):
            with open(sel.queue_file, "w", encoding="utf-8") as f:
                f.write("\n".join(CHAOS[i:i + 20]) + "\n")
            s = sel.run()
            dec = dict(s.get("decisions", []))
            for line in CHAOS[i:i + 20]:
                v = dec.get(line, "")
                if v.startswith("reject-filter") or v == "reject-llm":
                    results["chaos_reject"] += 1
                elif v.startswith("keep"):
                    results["chaos_kept"].append((line, v))
        # RELATED — từng cụm
        for cluster, lines in RELATED:
            with open(sel.queue_file, "w", encoding="utf-8") as f:
                f.write("\n".join(t for t, _ in lines) + "\n")
            s = sel.run()
            dec = dict(s.get("decisions", []))
            for text, expect in lines:
                v = dec.get(text, "")
                if expect == "neardup":
                    if v == "reject-filter:near-duplicate":
                        results["dup_pass"] += 1
                    else:
                        results["dup_fail"].append((cluster, text, v))
                else:
                    if v.startswith("keep"):
                        results["keep_pass"] += 1
                    else:
                        results["keep_fail"].append((cluster, text, v))
    finally:
        eng.stop()
    return results


def main():
    llm = "--llm" in sys.argv
    tmp = tempfile.mkdtemp(prefix="mem_eval_")

    print("=" * 60)
    print("  MEMORY EVAL — xử lý dữ liệu đầu vào Stage 2/3")
    print("=" * 60)

    print("\n[1] CHAOS — 210 case hỗn loạn (kỳ vọng REJECT)")
    chaos = eval_chaos_deterministic(tmp)
    print("    deterministic chặn : %d/%d (%.1f%%)"
          % (chaos["caught"], chaos["total"],
             100.0 * chaos["caught"] / chaos["total"]))
    print("    defer xuống LLM     : %d" % len(chaos["deferred"]))

    print("\n[2] RELATED — 105 case liên quan (kỳ vọng KEEP / NEARDUP)")
    rel = eval_related_deterministic(tmp)
    print("    keep đúng   : %d/%d" % (rel["keep_pass"], rel["keep_total"]))
    print("    neardup chặn: %d/%d" % (rel["dup_pass"], rel["dup_total"]))
    for cluster, text, verdict in rel["keep_fail"]:
        print("      ✗ FALSE-REJECT [%s] %r → %s" % (cluster, text[:60], verdict))
    for cluster, text, verdict in rel["dup_fail"]:
        print("      ✗ DUP-LỌT     [%s] %r → %s" % (cluster, text[:60], verdict))

    print("\n[3] REPLACE — 35 kịch bản × 3 version (kỳ vọng supersede)")
    rep = eval_replace(tmp)
    print("    transition pass: %d/%d" % (rep["transitions_pass"],
                                        rep["transitions_total"]))
    for name, why in rep["fails"]:
        print("      ✗ [%s] %s" % (name, why))

    if llm:
        print("\n[4] LLM TIER — phán xét thật bằng model trong models/")
        llm_res = eval_llm_tier(tmp)
        if llm_res:
            total_c = chaos["caught"] + llm_res["chaos_reject"]
            print("    CHAOS final reject : %d/%d (%.1f%%)"
                  % (total_c, chaos["total"],
                     100.0 * total_c / chaos["total"]))
            print("    RELATED keep đúng  : %d/%d"
                  % (llm_res["keep_pass"], rel["keep_total"]))
            print("    RELATED neardup    : %d/%d" % (llm_res["dup_pass"],
                                                    rel["dup_total"]))
            for line, v in llm_res["chaos_kept"][:15]:
                print("      ✗ JUNK-KEPT %r → %s" % (line[:60], v))
            for cluster, text, v in llm_res["keep_fail"]:
                print("      ✗ FALSE-REJECT-LLM [%s] %r → %s"
                      % (cluster, text[:60], v))

    print("\n(temp dir: %s)" % tmp)


if __name__ == "__main__":
    main()
