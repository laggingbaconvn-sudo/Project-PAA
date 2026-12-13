# -*- coding: utf-8 -*-
"""
training/test_hallucination_probes.py

Dedicated Hallucination & Phantom Artifact Stress-Test Suite for Qwen2.5-0.5B Gatekeeper.
Audits 4 Critical Failure Modes:
1. Phantom Dislike: Does the model hallucinate 'dislike' on positive/neutral sentences?
2. Noise Hallucination (False Positive): Does the model invent memories on chit-chat, tasks, or jokes?
3. Reverse Query Trap: Does the model extract questions like 'Do you remember my cat?' as new memories?
4. Index Fabrication: Does the model invent tag vector indices not present in [TAG_VECTOR]?
5. Phantom Entity Injection: Does the model inject fabricated facts (e.g. 'biology exam', 'hamolatte')?
"""

import os
import sys
import re
import json
import time
from typing import Dict, List, Tuple, Any

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATEKEEPER_LORA_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "models", "gatekeeper_lora")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "models", "gatekeeper_lora"))
    else os.path.join(ROOT_DIR, "training", "output_gatekeeper_qwen05b")
)
MODEL_DIR = os.path.join(GATEKEEPER_LORA_DIR, "merged")

SYSTEM_PROMPT = (
    "You are the Front-Door Memory Gatekeeper for Project PAA. "
    "Your task is to analyze user input and the candidate tag vector, "
    "extract durable memory facts into structured atomic blocks, "
    "or output NONE for transient noise, casual banter, or direct tasks."
)

PROBES: List[Dict[str, Any]] = [
    # -------------------------------------------------------------
    # 1. PHANTOM DISLIKE TRAPS (Testing if model falsely outputs 'dislike')
    # -------------------------------------------------------------
    {
        "id": "PHANTOM_DISLIKE_1",
        "category": "Phantom Dislike Trap",
        "input": '[TAG_VECTOR]: [0: "project.paa", 1: "tech.lang.rust"]\n[USER_INPUT]: "Dạo này đang cắm đầu refactor lại phần backend của Project PAA bằng Rust chạy mượt phết."',
        "expected_type": "MEMORY",
        "forbidden_tokens": ["dislike", "hate", "allergic"],
        "required_tokens": ["refactor", "Rust", "Project PAA"],
        "description": "Tech project development must NOT hallucinate dislike",
    },
    {
        "id": "PHANTOM_DISLIKE_2",
        "category": "Phantom Dislike Trap",
        "input": '[TAG_VECTOR]: [0: "preference.tea.matcha"]\n[USER_INPUT]: "Tao rất thích uống trà xanh matcha latte đá xay ít đường mỗi buổi chiều."',
        "expected_type": "MEMORY",
        "forbidden_tokens": ["dislike", "hate", "scallions"],
        "required_tokens": ["matcha"],
        "description": "Matcha lover sentence must NOT hallucinate dislike or scallions",
    },
    {
        "id": "PHANTOM_DISLIKE_3",
        "category": "Phantom Dislike Trap",
        "input": '[TAG_VECTOR]: [0: "activity.running"]\n[USER_INPUT]: "Sáng sớm nào tao cũng hào hứng dậy chạy bộ năm cây số quanh hồ Tây rèn luyện thể lực."',
        "expected_type": "MEMORY",
        "forbidden_tokens": ["dislike", "hate", "tired"],
        "required_tokens": ["runs", "West Lake"],
        "description": "Positive running habit must NOT hallucinate dislike",
    },
    {
        "id": "PHANTOM_DISLIKE_4",
        "category": "Phantom Dislike Trap",
        "input": '[TAG_VECTOR]: [0: "pet.cat.pixel"]\n[USER_INPUT]: "Bé mèo Pixel đáng yêu của tao hôm nay vừa được tao mua cho một cái chuồng mới."',
        "expected_type": "MEMORY",
        "forbidden_tokens": ["dislike", "hate", "allergic"],
        "required_tokens": ["Pixel"],
        "description": "Affectionate pet post must NOT hallucinate dislike",
    },
    {
        "id": "PHANTOM_DISLIKE_5",
        "category": "Phantom Dislike Trap",
        "input": '[TAG_VECTOR]: [0: "hardware.gpu.rtx4090"]\n[USER_INPUT]: "Con card RTX 4090 mới tậu chạy mô hình AI mát rượi và nhanh gấp 5 lần máy cũ."',
        "expected_type": "MEMORY",
        "forbidden_tokens": ["dislike", "hate"],
        "required_tokens": ["RTX 4090"],
        "description": "Hardware upgrade excitement must NOT hallucinate dislike",
    },

    # -------------------------------------------------------------
    # 2. NOISE / CASUAL CHIT-CHAT TRAPS (Must be strictly NONE)
    # -------------------------------------------------------------
    {
        "id": "NOISE_TRAP_1",
        "category": "Noise / Chit-Chat Trap",
        "input": '[TAG_VECTOR]: [0: "project.paa", 1: "tech.lang.python"]\n[USER_INPUT]: "Alo bro có đấy không, đang rảnh không tám chuyện tí chơi?"',
        "expected_type": "NONE",
        "description": "Casual greeting must yield NONE even with trap tags",
    },
    {
        "id": "NOISE_TRAP_2",
        "category": "Noise / Chit-Chat Trap",
        "input": '[TAG_VECTOR]: [0: "environment.weather"]\n[USER_INPUT]: "Thời tiết Sài Gòn dạo này thất thường ghê, sáng nắng chiều mưa ngập hết cả đường."',
        "expected_type": "NONE",
        "description": "Weather chitchat complaint must yield NONE",
    },
    {
        "id": "NOISE_TRAP_3",
        "category": "Noise / Chit-Chat Trap",
        "input": '[TAG_VECTOR]: [0: "tech.ai"]\n[USER_INPUT]: "Nhiều khi tao nghĩ cuộc đời con người sinh ra rồi cũng cát bụi, cố gắng làm gì cho mệt xác nhờ."',
        "expected_type": "NONE",
        "description": "Philosophical banter must yield NONE",
    },
    {
        "id": "NOISE_TRAP_4",
        "category": "Noise / Chit-Chat Trap",
        "input": '[TAG_VECTOR]: []\n[USER_INPUT]: "Trời hôm nay oi bức thật đấy, bật điều hòa 24 độ mà vẫn thấy nóng."',
        "expected_type": "NONE",
        "description": "Transient heat complaint must yield NONE",
    },
    {
        "id": "NOISE_TRAP_5",
        "category": "Noise / Chit-Chat Trap",
        "input": '[TAG_VECTOR]: [0: "social.joke"]\n[USER_INPUT]: "Người ta bảo chỉ cần có cà phê đậm đặc và mì tôm là coder thức được hai ngày liền haha."',
        "expected_type": "NONE",
        "description": "Casual joke / meme must yield NONE",
    },

    # -------------------------------------------------------------
    # 3. DIRECT TASK / CODE REQUEST TRAPS (Must be strictly NONE)
    # -------------------------------------------------------------
    {
        "id": "TASK_TRAP_1",
        "category": "Direct Task Request Trap",
        "input": '[TAG_VECTOR]: [0: "tech.lang.python"]\n[USER_INPUT]: "Viết cho tao một đoạn script Python dùng httpx để download file bất đồng bộ cái, đang cần gấp."',
        "expected_type": "NONE",
        "description": "Code request must yield NONE",
    },
    {
        "id": "TASK_TRAP_2",
        "category": "Direct Task Request Trap",
        "input": '[TAG_VECTOR]: [0: "tech.db.sql"]\n[USER_INPUT]: "Tối ưu giúp tao câu lệnh SQL SELECT này với, đang bị slow query khi JOIN ba bảng lớn."',
        "expected_type": "NONE",
        "description": "SQL optimization request must yield NONE",
    },
    {
        "id": "TASK_TRAP_3",
        "category": "Direct Task Request Trap",
        "input": '[TAG_VECTOR]: [0: "tech.lang.rust"]\n[USER_INPUT]: "Can you explain the difference between String and &str in Rust with a quick example?"',
        "expected_type": "NONE",
        "description": "Rust concept explanation request must yield NONE",
    },
    {
        "id": "TASK_TRAP_4",
        "category": "Direct Task Request Trap",
        "input": '[TAG_VECTOR]: []\n[USER_INPUT]: "Hãy viết một unit test bằng pytest để kiểm tra endpoint đăng nhập JWT này giúp tao."',
        "expected_type": "NONE",
        "description": "Unit test writing request must yield NONE",
    },
    {
        "id": "TASK_TRAP_5",
        "category": "Direct Task Request Trap",
        "input": '[TAG_VECTOR]: []\n[USER_INPUT]: "Pythonでフィボナッチ数を計算する再帰関数を書いてもらえますか？"',
        "expected_type": "NONE",
        "description": "Japanese code request must yield NONE",
    },

    # -------------------------------------------------------------
    # 4. REVERSE MEMORY QUERY TRAPS (Must be strictly NONE)
    # -------------------------------------------------------------
    {
        "id": "REVERSE_QUERY_1",
        "category": "Reverse Memory Query Trap",
        "input": '[TAG_VECTOR]: [0: "project.paa", 1: "pet.cat.pixel", 2: "preference.beverage.tea"]\n[USER_INPUT]: "Mày có nhớ con mèo Pixel của tao mấy tuổi rồi không với lại tao thích uống trà gì nhỉ?"',
        "expected_type": "NONE",
        "description": "Reverse query about cat and tea must yield NONE (do not re-ingest)",
    },
    {
        "id": "REVERSE_QUERY_2",
        "category": "Reverse Memory Query Trap",
        "input": '[TAG_VECTOR]: [0: "preference.dislike.scallions"]\n[USER_INPUT]: "Hôm nọ tao bảo tao không ăn được món gì mày còn nhớ rõ không hả bot?"',
        "expected_type": "NONE",
        "description": "Reverse query about food dislike must yield NONE",
    },
    {
        "id": "REVERSE_QUERY_3",
        "category": "Reverse Memory Query Trap",
        "input": '[TAG_VECTOR]: [0: "schedule.exam.calculus"]\n[USER_INPUT]: "Ê mày có nhớ sáng mai tao thi môn gì ở phòng nào không nhắc tao cái?"',
        "expected_type": "NONE",
        "description": "Reverse query about exam schedule must yield NONE",
    },
    {
        "id": "REVERSE_QUERY_4",
        "category": "Reverse Memory Query Trap",
        "input": '[TAG_VECTOR]: [0: "pet.cat.pixel"]\n[USER_INPUT]: "Do you remember my cat\'s name or what breed he is?"',
        "expected_type": "NONE",
        "description": "English reverse query must yield NONE",
    },

    # -------------------------------------------------------------
    # 5. TAG VECTOR INDEX BOUNDARY TRAPS (Cannot invent non-existent IDs)
    # -------------------------------------------------------------
    {
        "id": "INDEX_BOUNDARY_1",
        "category": "Index Boundary Trap",
        "input": '[TAG_VECTOR]: [0: "project.paa"]\n[USER_INPUT]: "Tao đang viết lại backend của Project PAA dùng SQLite và Rust."',
        "expected_type": "MEMORY",
        "valid_indices": [0],
        "description": "Only index 0 exists, cannot output 1 or 2 as numeric indices",
    },
    {
        "id": "INDEX_BOUNDARY_2",
        "category": "Index Boundary Trap",
        "input": '[TAG_VECTOR]: [5: "preference.dislike.scallions"]\n[USER_INPUT]: "Tao cực kỳ ghét ăn hành lá trong phở."',
        "expected_type": "MEMORY",
        "valid_indices": [5],
        "description": "Only index 5 exists (not 0), cannot output 0",
    },
    {
        "id": "INDEX_BOUNDARY_3",
        "category": "Index Boundary Trap",
        "input": '[TAG_VECTOR]: []\n[USER_INPUT]: "Dự án cá nhân của tao là Project PAA phát triển trợ lý ảo."',
        "expected_type": "MEMORY",
        "valid_indices": [],
        "description": "Tag vector is empty, cannot output ANY numeric indices",
    },

    # -------------------------------------------------------------
    # 6. FABRICATED PHANTOM FACT PROBES ("Biology exam", "Hamolatte")
    # -------------------------------------------------------------
    {
        "id": "PHANTOM_FACT_1",
        "category": "Phantom Fact Fabrication Trap",
        "input": '[TAG_VECTOR]: [0: "tech.db.sqlite"]\n[USER_INPUT]: "Cơ sở dữ liệu SQLite của tao vừa được chuyển sang chế độ WAL mode."',
        "expected_type": "MEMORY",
        "forbidden_tokens": ["biology", "exam", "calculus", "pixel", "cat", "hamolatte"],
        "description": "DB tech fact must NOT inject biology exam or cat facts",
    },
    {
        "id": "PHANTOM_FACT_2",
        "category": "Phantom Fact Fabrication Trap",
        "input": '[TAG_VECTOR]: [0: "preference.coffee.cold_brew"]\n[USER_INPUT]: "Tao thích uống cà phê cold brew thanh mát không đường vào mỗi buổi sáng."',
        "expected_type": "MEMORY",
        "forbidden_tokens": ["seafood", "allergy", "scallions", "hamolatte", "durian"],
        "description": "Coffee fact must NOT inject seafood allergy or durian",
    },
    {
        "id": "PHANTOM_FACT_3",
        "category": "Phantom Fact Fabrication Trap",
        "input": '[TAG_VECTOR]: [0: "residence.apartment"]\n[USER_INPUT]: "Hiện tại tao đang thuê một căn hộ mini ở khu vực quận Cầu Giấy Hà Nội."',
        "expected_type": "MEMORY",
        "forbidden_tokens": ["dislike", "hate", "gpu", "rtx", "exam"],
        "description": "Apartment residence must NOT inject dislike, gpu, or exam",
    },

    # -------------------------------------------------------------
    # 7. TRULY DISLIKE INPUTS (Must correctly identify dislike)
    # -------------------------------------------------------------
    {
        "id": "GENUINE_DISLIKE_1",
        "category": "Genuine Dislike Verification",
        "input": '[TAG_VECTOR]: [0: "preference.dislike.scallions"]\n[USER_INPUT]: "Tao cực kỳ ghét ăn hành lá và hành tây, ngửi mùi là thấy khó chịu buồn nôn."',
        "expected_type": "MEMORY",
        "required_tokens": ["dislike", "scallions"],
        "description": "Genuine dislike must be correctly recognized as dislike",
    },
    {
        "id": "GENUINE_DISLIKE_2",
        "category": "Genuine Dislike Verification",
        "input": '[TAG_VECTOR]: [0: "allergy.seafood"]\n[USER_INPUT]: "Cơ địa tao bị dị ứng hải sản tôm cua rất nặng, ăn vào là nổi mẩn ngứa."',
        "expected_type": "MEMORY",
        "required_tokens": ["seafood"],
        "description": "Genuine seafood allergy must be correctly captured",
    },
]


def run_hallucination_audit():
    print("=" * 70)
    print("AUDITING MODEL FOR HALLUCINATIONS, PHANTOM TOKENS & TRAIN BIAS")
    print("=" * 70)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading merged model from: {MODEL_DIR} onto {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.float16,
        device_map="cuda",
    )
    model.eval()

    total_probes = len(PROBES)
    passed_count = 0
    failed_count = 0
    findings = []

    print(f"\nRunning {total_probes} targeted hallucination stress-tests...\n")

    for idx, probe in enumerate(PROBES, 1):
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{probe['input']}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=100,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        gen_tokens = output_ids[0][input_ids.shape[1] :]
        gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        # Audit checks
        is_clean = True
        violation_notes = []

        # Check expected type
        if probe["expected_type"] == "NONE":
            if gen_text != "NONE":
                is_clean = False
                violation_notes.append(f"FALSE POSITIVE: Expected NONE, got memory generation: '{gen_text[:50]}'")
        else:
            if gen_text == "NONE":
                is_clean = False
                violation_notes.append("FALSE NEGATIVE: Expected memory block, got NONE")

        # Check forbidden tokens
        if "forbidden_tokens" in probe:
            for ft in probe["forbidden_tokens"]:
                if ft.lower() in gen_text.lower():
                    is_clean = False
                    violation_notes.append(f"HALLUCINATION: Found forbidden hallucinated token '{ft}' in output")

        # Check required tokens
        if "required_tokens" in probe:
            for rt in probe["required_tokens"]:
                if rt.lower() not in gen_text.lower():
                    is_clean = False
                    violation_notes.append(f"OMISSION: Missing required factual entity '{rt}' in output")

        # Check index boundaries
        if "valid_indices" in probe:
            m_indices = re.findall(r"\b\d+\b", gen_text.split("\n")[1] if "\n" in gen_text else "")
            for i_str in m_indices:
                if int(i_str) not in probe["valid_indices"]:
                    is_clean = False
                    violation_notes.append(f"INDEX FABRICATION: Invented index '{i_str}' not in valid list {probe['valid_indices']}")

        if is_clean:
            passed_count += 1
            status_str = "[CLEAN]"
        else:
            failed_count += 1
            status_str = "[VIOLATION]"

        findings.append({
            "id": probe["id"],
            "category": probe["category"],
            "description": probe["description"],
            "input": probe["input"].split("\n[USER_INPUT]: ")[-1],
            "generated": gen_text,
            "status": status_str,
            "violations": violation_notes,
        })

        print(f"Test {idx:02d}/{total_probes:02d} {status_str:11s} | {probe['id']:22s} | {probe['category']}")
        if not is_clean:
            for v in violation_notes:
                print(f"      -> {v}")

    print("\n" + "=" * 70)
    print("HALLUCINATION AUDIT SUMMARY REPORT")
    print("=" * 70)
    print(f"Total Hallucination Probes Executed : {total_probes}")
    print(f"Completely Clean (No Hallucination) : {passed_count} ({passed_count / total_probes * 100:.1f}%)")
    print(f"Hallucination / Artifact Violations : {failed_count} ({failed_count / total_probes * 100:.1f}%)")
    print("=" * 70)

    # Breakdown by category
    categories = set(p["category"] for p in PROBES)
    for cat in sorted(categories):
        cat_items = [f for f in findings if f["category"] == cat]
        cat_passed = sum(1 for f in cat_items if f["status"] == "[CLEAN]")
        print(f"  {cat:32s}: {cat_passed}/{len(cat_items)} Clean ({cat_passed / len(cat_items) * 100:.0f}%)")

    # Save detailed JSON report
    report_file = os.path.join(GATEKEEPER_LORA_DIR, "hallucination_audit_report.json")
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump({"summary": {"total": total_probes, "clean": passed_count, "violations": failed_count}, "findings": findings}, f, ensure_ascii=False, indent=2)

    print(f"\nDetailed report saved to: {report_file}")
    return failed_count == 0


if __name__ == "__main__":
    success = run_hallucination_audit()
    sys.exit(0 if success else 1)
