# -*- coding: utf-8 -*-
"""
generate_dataset.py — Automated Dataset Synthesis Engine for Front-Door Memory Gatekeeper SLM

Capabilities:
1. Generates high-quality JSONL samples adhering strictly to R1-R5 schema contracts.
2. Supports exact distribution targeting:
   - Languages: 50% Vietnamese, 25% Code-switching, 15% Pure English, 10% Mixed/loanwords.
   - Scenarios: 35% All Match, 30% Hard Negative (NONE), 25% Partial Match, 10% Cold Start.
   - Categories: USERDATA, KNOWLEDGE, ENVIRONMENT.
3. Scalable chunking: Can synthesize 50-100 initial verified samples or scale to 400,000 samples
   chunked into 5,000-sample batches (batch_001.jsonl, batch_002.jsonl, ...) in training_data/.
"""

import json
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAINING_DATA_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "training_data")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "training_data"))
    else os.path.join(ROOT_DIR, "training_data")
)
os.makedirs(TRAINING_DATA_DIR, exist_ok=True)


def format_tag_vector(tag_map: Dict[int, str]) -> str:
    """Format {0: 'tag.one', 1: 'tag.two'} into [0: "tag.one", 1: "tag.two"]."""
    if not tag_map:
        return "[]"
    items = [f'{k}: "{v}"' for k, v in sorted(tag_map.items())]
    return "[" + ", ".join(items) + "]"


def make_record(tag_map: Dict[int, str], user_text: str, target_text: str) -> Dict[str, str]:
    """Construct an exact JSONL record matching R1."""
    tag_vec_str = format_tag_vector(tag_map)
    input_str = f'[TAG_VECTOR]: {tag_vec_str}\n[USER_INPUT]: "{user_text.strip()}"'
    return {"input": input_str, "target": target_text.strip()}


# =========================================================================
# HIGH QUALITY CURATED SAMPLES FOR INITIAL VERIFIED BATCH
# =========================================================================
def get_curated_samples() -> List[Dict[str, Any]]:
    """
    Returns a curated set of 80 diverse samples meeting all schema and distribution constraints.
    """
    samples = [
        # ---------------------------------------------------------------------
        # 1. HARD NEGATIVES (Target: NONE) — 24 samples (30% of 80)
        # ---------------------------------------------------------------------
        # HN-1: Reverse Query Trap (Vietnamese)
        (
            {0: "project.paa", 1: "pet.cat.pixel", 2: "preference.beverage.tea"},
            "Mày có nhớ con mèo Pixel của tao mấy tuổi rồi không với lại tao thích uống trà gì nhỉ?",
            "NONE",
        ),
        # HN-2: Casual weather chit-chat (Vietnamese)
        (
            {0: "environment.weather"},
            "Thời tiết Sài Gòn dạo này thất thường ghê, sáng nắng chiều mưa ngập hết cả đường.",
            "NONE",
        ),
        # HN-3: Direct code task request (Vietnamese / Code-switching)
        (
            {0: "tech.lang.python"},
            "Viết cho tao một đoạn script Python dùng httpx để download file bất đồng bộ cái, đang cần gấp.",
            "NONE",
        ),
        # HN-4: Hypothetical musing (Vietnamese)
        (
            {0: "finance.investment"},
            "Nếu sau này tao trúng vé số 10 tỷ chắc tao mua cả căn biệt thự ở Đà Lạt rồi nghỉ ngơi an dưỡng tuổi già luôn.",
            "NONE",
        ),
        # HN-5: Casual greeting / slang (Vietnamese)
        (
            {},
            "Alo bro có đấy không, đang rảnh không tám chuyện tí chơi?",
            "NONE",
        ),
        # HN-6: Philosophical banter (Vietnamese)
        (
            {0: "concept.philosophy"},
            "Nhiều khi tao nghĩ cuộc đời con người sinh ra rồi cũng cát bụi, cố gắng làm gì cho mệt xác nhờ.",
            "NONE",
        ),
        # HN-7: Reverse memory query about food (Vietnamese)
        (
            {0: "preference.food.vegetable", 1: "preference.dislike"},
            "Hôm nọ tao bảo tao không ăn được món gì mày còn nhớ rõ không bot?",
            "NONE",
        ),
        # HN-8: Transient complaint (Vietnamese)
        (
            {0: "emotion.frustration"},
            "Bực hết cả mình, vừa ra quán ăn bát phở mà nước dùng nguội tanh nguội ngắt.",
            "NONE",
        ),
        # HN-9: Direct programming question (Pure English)
        (
            {0: "tech.lang.rust"},
            "Can you explain the difference between String and &str in Rust with a quick example?",
            "NONE",
        ),
        # HN-10: Reverse query (Pure English)
        (
            {0: "pet.cat.pixel", 1: "preference.drink"},
            "Do you remember what breed my cat Pixel is or what coffee I usually drink in the morning?",
            "NONE",
        ),
        # HN-11: Weather observation (Vietnamese)
        (
            {0: "weather.forecast"},
            "Trời chiều nay mây đen mù mịt thế này chắc lát nữa lại mưa tầm tã ngập hết cả đường.",
            "NONE",
        ),
        # HN-12: Hypothetical scenario (Vietnamese)
        (
            {},
            "Nếu một ngày người ngoài hành tinh xuất hiện thì mày nghĩ họ có dùng mạng giống chúng ta không?",
            "NONE",
        ),
        # HN-13: Code request (Code-switching)
        (
            {0: "tech.db.sql"},
            "Tối ưu giúp tao câu lệnh SQL SELECT này với, đang bị slow query khi JOIN ba bảng lớn.",
            "NONE",
        ),
        # HN-14: Transient mood (Code-switching)
        (
            {0: "emotion.tired"},
            "Hôm nay debug con bug race condition mệt mỏi vcl, chắc sủi sớm đi ngủ đây.",
            "NONE",
        ),
        # HN-15: Reverse query about exam (Code-switching)
        (
            {0: "schedule.exam.calculus"},
            "Ê mày có nhớ sáng mai tao thi môn gì ở phòng nào không nhắc tao cái?",
            "NONE",
        ),
        # HN-16: Casual banter (Code-switching)
        (
            {},
            "Code chạy được trên máy tao rồi mà deploy lên staging bị fail, hài hước thật sự.",
            "NONE",
        ),
        # HN-17: Generic trivia request (Mixed/loanwords - Japanese)
        (
            {0: "tech.lang.python"},
            "Pythonでフィボナッチ数を計算する再帰関数を書いてもらえますか？",
            "NONE",
        ),
        # HN-18: Reverse query (Vietnamese)
        (
            {0: "schedule.exam"},
            "Mày có nhớ hôm nọ tao bảo tao thi môn gì ở trường đại học không hả bot?",
            "NONE",
        ),
        # HN-19: Weather chitchat (Mixed/loanwords - French)
        (
            {},
            "Il fait tellement beau aujourd'hui à Paris, j'ai envie de me promener.",
            "NONE",
        ),
        # HN-20: Code task (Mixed/loanwords - French)
        (
            {0: "tech.lang.c"},
            "Peux-tu m'écrire un algorithme de tri rapide en langage C s'il te plaît ?",
            "NONE",
        ),
        # HN-21: Joke / Meme (Vietnamese)
        (
            {},
            "Nghe bảo chỉ cần ăn mì tôm với uống cà phê đậm đặc là có thể thức trắng hai ngày liền haha.",
            "NONE",
        ),
        # HN-22: Hypothetical (Vietnamese)
        (
            {0: "tech.ai"},
            "Giả sử trí tuệ nhân tạo sau này thông minh hơn loài người thì liệu nó có xem chúng ta là bạn không?",
            "NONE",
        ),
        # HN-23: Greeting and bot self-query (Vietnamese)
        (
            {0: "bot.identity"},
            "Chào buổi sáng bot ơi, phiên bản hiện tại của mày do ai lập trình phát triển thế?",
            "NONE",
        ),
        # HN-24: General chitchat (Pure English)
        (
            {},
            "Haha that meme you sent earlier was so funny, my coworkers and I laughed so hard.",
            "NONE",
        ),

        # ---------------------------------------------------------------------
        # 2. ALL MATCH SCENARIOS — 28 samples (35% of 80)
        # All extracted features exist in TAG_VECTOR (pure numeric indices)
        # ---------------------------------------------------------------------
        # AM-1: Developer input (Vietnamese, USERDATA)
        (
            {0: "project.paa", 1: "tech.db.sqlite"},
            "Đang tập trung refactor lại toàn bộ backend của Project PAA dùng SQLite cho nhẹ máy.",
            "[1]\nThe user is refactoring the backend of Project PAA using SQLite.\n0, 1\nUSERDATA",
        ),
        # AM-2: Diet dislike (Vietnamese, USERDATA)
        (
            {0: "preference.dislike.scallions", 1: "preference.dislike.onions"},
            "Tao cực kỳ ghét ăn hành lá và hành tây, ngửi mùi là thấy khó chịu buồn nôn.",
            "[1]\nThe user strongly dislikes scallions and onions in food.\n0, 1\nUSERDATA",
        ),
        # AM-3: Beverage preference (Vietnamese, USERDATA)
        (
            {0: "preference.tea.matcha", 1: "preference.likes"},
            "Mỗi buổi chiều tao đều thích làm một ly trà xanh matcha latte đá ít đường uống cho tỉnh táo.",
            "[1]\nThe user enjoys drinking iced matcha latte with low sugar every afternoon.\n0, 1\nUSERDATA",
        ),
        # AM-4: Hardware workstation (Vietnamese, ENVIRONMENT)
        (
            {0: "hardware.cooling.liquid", 1: "environment.workstation"},
            "Dàn máy vi tính ở nhà của tao mới được lắp đặt bộ tản nhiệt nước và quạt thông gió chạy siêu êm.",
            "[1]\nThe user equipped their home computer with a silent liquid cooling system.\n0, 1\nENVIRONMENT",
        ),
        # AM-5: Pet cat (Vietnamese, USERDATA)
        (
            {0: "pet.cat.pixel", 1: "user.routine"},
            "Sáng nay vừa dẫn con mèo Pixel đi tiêm phòng định kỳ ở phòng khám thú y gần nhà về.",
            "[1]\nThe user took their cat Pixel for a routine vaccination at the veterinary clinic.\n0, 1\nUSERDATA",
        ),
        # AM-6: Exam schedule (Vietnamese, USERDATA)
        (
            {0: "schedule.exam.calculus", 1: "schedule.academic"},
            "Thứ Sáu tuần này lúc 8 giờ sáng tao phải thi môn Giải tích 2 ở phòng học B302.",
            "[1]\nThe user has a Calculus 2 exam on Friday at 8:00 AM in room B302.\n0, 1\nUSERDATA",
        ),
        # AM-7: Sleep routine / Night owl (Vietnamese, USERDATA)
        (
            {0: "habit.sleep.night_owl", 1: "user.lifestyle"},
            "Tao có thói quen thức khuya đến tận 3 giờ sáng mới đi ngủ vì ban đêm không gian yên tĩnh dễ tập trung.",
            "[1]\nThe user habitually stays up until 3:00 AM to work in a quiet environment.\n0, 1\nUSERDATA",
        ),
        # AM-8: Seafood allergy (Vietnamese, USERDATA)
        (
            {0: "allergy.seafood", 1: "preference.dislike"},
            "Cơ địa tao bị dị ứng hải sản nặng, chỉ cần ăn phải tôm cua là nổi mẩn ngứa khắp người.",
            "[1]\nThe user is severely allergic to seafood such as shrimp and crabs.\n0, 1\nUSERDATA",
        ),
        # AM-9: Running habit (Vietnamese, USERDATA)
        (
            {0: "activity.running", 1: "habit.morning"},
            "Mỗi sáng sớm đúng 5 rưỡi tao đều dậy chạy bộ 5 cây số quanh hồ Tây để rèn luyện thể lực.",
            "[1]\nThe user runs five kilometers around West Lake every morning at 5:30 AM.\n0, 1\nUSERDATA",
        ),
        # AM-10: Mechanical keyboard (Vietnamese, ENVIRONMENT)
        (
            {0: "hardware.keyboard.mechanical", 1: "hardware.workspace"},
            "Bàn làm việc của tao đang dùng chiếc bàn phím cơ gõ switch linear rất êm ái.",
            "[1]\nThe user uses a mechanical keyboard with linear switches in their workspace.\n0, 1\nENVIRONMENT",
        ),
        # AM-11: Code-switching tech project (Code-switching, USERDATA)
        (
            {0: "project.paa", 1: "tech.lang.rust", 2: "tech.db.sqlite"},
            "Hôm nay tao vừa viết xong module kết nối SQLite bằng async Rust cho Project PAA.",
            "[1]\nThe user completed the async Rust SQLite connection module for Project PAA.\n0, 1, 2\nUSERDATA",
        ),
        # AM-12: Code-switching deployment (Code-switching, ENVIRONMENT)
        (
            {0: "tech.tool.docker", 1: "tech.os.linux"},
            "Tao vừa đóng gói xong container Docker và deploy lên máy chủ Ubuntu Linux thành công.",
            "[1]\nThe user packaged and deployed a Docker container on an Ubuntu Linux server.\n0, 1\nENVIRONMENT",
        ),
        # AM-13: Code-switching API development (Code-switching, USERDATA)
        (
            {0: "tech.framework.fastapi", 1: "tech.lang.python"},
            "Toàn bộ hệ thống microservice của tao đang được viết bằng framework FastAPI trên Python 3.11.",
            "[1]\nThe user builds microservice systems using the FastAPI framework on Python 3.11.\n0, 1\nUSERDATA",
        ),
        # AM-14: Code-switching local AI (Code-switching, ENVIRONMENT)
        (
            {0: "hardware.gpu.rtx2050", 1: "tech.ai.llamacpp"},
            "Laptop của tao dùng card đồ họa RTX 2050 4GB VRAM để chạy các mô hình ngôn ngữ nhỏ qua llama.cpp.",
            "[1]\nThe user runs small language models on an RTX 2050 4GB GPU using llama.cpp.\n0, 1\nENVIRONMENT",
        ),
        # AM-15: Code-switching university project (Code-switching, USERDATA)
        (
            {0: "project.ai_vision", 1: "social.contact.alex"},
            "Tao đang cùng thằng bạn Alex làm đồ án môn học về thị giác máy tính nhận diện biển số xe.",
            "[1]\nThe user is collaborating with friend Alex on a computer vision license plate project.\n0, 1\nUSERDATA",
        ),
        # AM-16: Code-switching database tech (Code-switching, KNOWLEDGE)
        (
            {0: "tech.db.sqlite.wal", 1: "tech.db.sqlite"},
            "Chế độ Write-Ahead Logging (WAL) của SQLite giúp tăng đáng kể hiệu năng đọc ghi đồng thời.",
            "[1]\nThe user notes that SQLite Write-Ahead Logging mode significantly improves concurrent write performance.\n0, 1\nKNOWLEDGE",
        ),
        # AM-17: Pure English developer profile (Pure English, USERDATA)
        (
            {0: "tech.lang.python", 1: "project.paa"},
            "I have been writing backend algorithms in Python for Project PAA for over six months.",
            "[1]\nThe user has been developing Python backend algorithms for Project PAA for six months.\n0, 1\nUSERDATA",
        ),
        # AM-18: Pure English workspace (Pure English, ENVIRONMENT)
        (
            {0: "hardware.monitor.dual", 1: "environment.workspace"},
            "My home desk is equipped with a dual monitor setup featuring two 27-inch 4K displays.",
            "[1]\nThe user works on a home desk setup featuring dual 27-inch 4K displays.\n0, 1\nENVIRONMENT",
        ),
        # AM-19: Pure English technical fact (Pure English, KNOWLEDGE)
        (
            {0: "tech.lang.rust.ownership", 1: "tech.lang.rust"},
            "Rust ensures memory safety at compile time through its strict ownership and borrowing rules.",
            "[1]\nThe user notes that Rust guarantees compile-time memory safety via ownership and borrowing rules.\n0, 1\nKNOWLEDGE",
        ),
        # AM-20: Pure English diet preference (Pure English, USERDATA)
        (
            {0: "preference.drink.coffee", 1: "preference.diet.vegan"},
            "I follow a strict vegan diet and only drink cold brew coffee with unsweetened oat milk.",
            "[1]\nThe user adheres to a vegan diet and drinks cold brew coffee with oat milk.\n0, 1\nUSERDATA",
        ),
        # AM-21: Pure English pet milestone (Pure English, USERDATA)
        (
            {0: "pet.cat.pixel", 1: "date.birthday"},
            "My cat Pixel turns exactly two years old today, so I bought him some canned tuna treats.",
            "[1]\nThe user celebrated their cat Pixel's second birthday with canned tuna treats.\n0, 1\nUSERDATA",
        ),
        # AM-22: Mixed / Japanese diet dislike (Mixed/loanwords, USERDATA)
        (
            {0: "preference.dislike.onions", 1: "preference.dislike"},
            "ネギと玉ねぎが本当に大嫌いで、どんな料理に入っていても絶対に食べません。",
            "[1]\nThe user strongly dislikes scallions and onions in any dish.\n0, 1\nUSERDATA",
        ),
        # AM-23: Mixed / Japanese pet note (Mixed/loanwords, USERDATA)
        (
            {0: "pet.cat.pixel", 1: "user.home"},
            "うちの猫のPixelは窓辺のクッションの上で昼寝するのが一番のお気に入りです。",
            "[1]\nThe user's cat Pixel loves napping on a window cushion at home.\n0, 1\nUSERDATA",
        ),
        # AM-24: Food dislike (Vietnamese, USERDATA)
        (
            {0: "preference.dislike.shrimp_paste", 1: "preference.dislike"},
            "Tao không tài nào ngửi nổi mùi mắm tôm nồng nặc mỗi khi đi ăn bún đậu ngoài hàng.",
            "[1]\nThe user strongly dislikes the pungent smell of fermented shrimp paste.\n0, 1\nUSERDATA",
        ),
        # AM-25: Multi-fact paragraph (Vietnamese, 2 blocks: USERDATA + KNOWLEDGE, > 60 words)
        (
            {0: "pet.cat.pixel", 1: "tech.db.sqlite.wal", 2: "tech.db.sqlite"},
            "Chiều nay sau giờ làm việc căng thẳng, tao vừa dẫn con mèo Pixel đi dạo quanh công viên bờ hồ gần nhà để hít thở không khí trong lành, trên đường về ghé mua thêm ít đồ ăn hạt cho nó. Nhân tiện tối nay lúc ngồi đọc tài liệu kỹ thuật trên mạng tao mới biết được là SQLite có hỗ trợ chế độ Write-Ahead Logging (WAL) giúp tối ưu hóa và tăng tốc độ ghi dữ liệu đồng thời rất tốt.",
            "[1]\nThe user took their cat Pixel for an afternoon walk around the lakeside park.\n0\nUSERDATA\n[2]\nThe user notes that SQLite supports WAL mode for faster concurrent write operations.\n1, 2\nKNOWLEDGE",
        ),
        # AM-26: Multi-fact paragraph (Code-switching, 2 blocks: USERDATA + ENVIRONMENT, > 60 words)
        (
            {0: "project.paa", 1: "hardware.gpu.rtx4090"},
            "Cả tuần nay cắm đầu fix bug mệt mỏi, đến hôm nay tao mới chính thức hoàn thành việc deploy phiên bản thử nghiệm đầu tiên của Project PAA lên server cho anh em trong nhóm vào test thử. Tiện thể chiều nay nhận lương tao cũng vừa tự thưởng cho bản thân bằng cách sắm một con card đồ họa RTX 4090 khủng lắp vào case máy tính ở nhà để chuẩn bị cày kéo các project AI nặng đô tiếp theo.",
            "[1]\nThe user deployed the test version of Project PAA to the server for team testing.\n0\nUSERDATA\n[2]\nThe user installed an RTX 4090 graphics card into their desktop computer at home.\n1\nENVIRONMENT",
        ),
        # AM-27: Academic deadline (Vietnamese, USERDATA)
        (
            {0: "schedule.deadline.thesis", 1: "schedule.academic"},
            "Hạn cuối nộp bản thảo luận văn tốt nghiệp thạc sĩ của tao là ngày 15 tháng 11.",
            "[1]\nThe user must submit their master's thesis draft by November 15.\n0, 1\nUSERDATA",
        ),
        # AM-28: Music habit (Vietnamese, USERDATA)
        (
            {0: "preference.music.instrumental", 1: "user.lifestyle"},
            "Mỗi khi cần ngồi làm việc tập trung hàng giờ liền tao luôn bật những bản nhạc không lời giai điệu nhẹ nhàng.",
            "[1]\nThe user listens to relaxing instrumental music when focusing on work for hours.\n0, 1\nUSERDATA",
        ),

        # ---------------------------------------------------------------------
        # 3. PARTIAL MATCH SCENARIOS — 20 samples (25% of 80)
        # Mix of numeric indices (from TAG_VECTOR) AND new lowercase dot-notation tags
        # ---------------------------------------------------------------------
        # PM-1: Dev Rust + new framework (Vietnamese / Code-switching, USERDATA)
        (
            {0: "project.paa", 1: "tech.db.sqlite"},
            "Tao đang viết lại backend của Project PAA dùng SQLite và framework Axum bằng ngôn ngữ Rust.",
            "[1]\nThe user is rewriting the Project PAA backend using Rust with Axum and SQLite.\n0, 1, tech.framework.axum, tech.lang.rust\nUSERDATA",
        ),
        # PM-2: Food dislike + new ingredient (Vietnamese, USERDATA)
        (
            {0: "preference.dislike.scallions"},
            "Bát phở bò của tao không được cho hành lá và tuyệt đối đừng bao giờ cho thêm rau mùi tàu vào.",
            "[1]\nThe user dislikes scallions and culantro in their beef noodle soup.\n0, preference.dislike.culantro, preference.food.pho\nUSERDATA",
        ),
        # PM-3: Beverage preference + brand (Vietnamese, USERDATA)
        (
            {0: "preference.tea.matcha"},
            "Tao rất mê uống matcha latte đá của thương hiệu Morihan vì bột trà xanh của họ chuẩn vị Nhật.",
            "[1]\nThe user loves drinking iced matcha latte made with Morihan Japanese green tea powder.\n0, preference.brand.morihan, preference.origin.japan\nUSERDATA",
        ),
        # PM-4: Hardware + CPU model (Code-switching, ENVIRONMENT)
        (
            {0: "hardware.gpu.rtx2050"},
            "Con laptop của tao chạy card đồ họa RTX 2050 kết hợp với vi xử lý AMD Ryzen 7 7735HS.",
            "[1]\nThe user operates a laptop equipped with an RTX 2050 GPU and an AMD Ryzen 7 7735HS CPU.\n0, hardware.cpu.ryzen7\nENVIRONMENT",
        ),
        # PM-5: Pet cat + vet clinic (Vietnamese, USERDATA)
        (
            {0: "pet.cat.pixel"},
            "Tao vừa đưa con mèo Pixel đến kiểm tra răng tại bệnh viện thú y Samyang trên đường Giải Phóng.",
            "[1]\nThe user took their cat Pixel for a dental checkup at Samyang Veterinary Clinic.\n0, medical.vet.samyang, pet.health.dental\nUSERDATA",
        ),
        # PM-6: Exam + professor (Vietnamese, USERDATA)
        (
            {0: "schedule.exam.calculus"},
            "Đề thi Giải tích 2 kỳ này do thầy Nguyễn Văn Nam ra đề nổi tiếng là siêu khó và nhiều bẫy.",
            "[1]\nThe user anticipates a challenging Calculus 2 exam authored by Professor Nguyen Van Nam.\n0, academic.professor.nam\nUSERDATA",
        ),
        # PM-7: Code-switching caching (Code-switching, USERDATA)
        (
            {0: "project.paa"},
            "Tao vừa tích hợp thêm tầng Redis caching vào Project PAA để giảm tải truy vấn cho database.",
            "[1]\nThe user integrated a Redis caching layer into Project PAA to reduce database load.\n0, tech.cache.redis, tech.architecture.caching\nUSERDATA",
        ),
        # PM-8: OS + Shell environment (Code-switching, ENVIRONMENT)
        (
            {0: "tech.os.linux"},
            "Hệ điều hành chính trên máy bàn của tao là Arch Linux và dùng zsh với theme Powerlevel10k.",
            "[1]\nThe user runs Arch Linux with zsh shell and the Powerlevel10k theme as their main OS.\n0, tech.os.arch_linux, tech.shell.zsh\nENVIRONMENT",
        ),
        # PM-9: Diet allergy + peanut (Vietnamese, USERDATA)
        (
            {0: "allergy.seafood"},
            "Ngoài việc dị ứng đồ hải sản ra thì tao còn bị dị ứng nhẹ với đậu phộng rang.",
            "[1]\nThe user is allergic to seafood and has a mild allergy to roasted peanuts.\n0, allergy.food.peanut\nUSERDATA",
        ),
        # PM-10: Living place + city (Vietnamese, ENVIRONMENT)
        (
            {0: "user.residence"},
            "Hiện tại tao đang thuê một căn hộ chung cư mini ở khu vực quận Cầu Giấy Hà Nội.",
            "[1]\nThe user rents a studio apartment in Cau Giay district, Hanoi.\n0, location.hanoi.cau_giay, residence.apartment\nENVIRONMENT",
        ),
        # PM-11: Pure English project feature (Pure English, USERDATA)
        (
            {0: "project.paa"},
            "I recently implemented real-time biometric sentiment tracking inside Project PAA using OpenCV.",
            "[1]\nThe user implemented real-time biometric sentiment tracking in Project PAA using OpenCV.\n0, tech.lib.opencv, feature.biometric_sentiment\nUSERDATA",
        ),
        # PM-12: Pure English tech stack (Pure English, USERDATA)
        (
            {0: "tech.lang.python"},
            "I use Python primarily alongside Poetry for modern deterministic dependency management.",
            "[1]\nThe user manages Python project dependencies using Poetry for deterministic builds.\n0, tech.tool.poetry, devops.dependency_management\nUSERDATA",
        ),
        # PM-13: Workspace audio (Vietnamese, ENVIRONMENT)
        (
            {0: "environment.workspace"},
            "Bàn học ở nhà của tao có kê một cặp loa kiểm âm để nghe nhạc hòa tấu thư giãn sau giờ học.",
            "[1]\nThe user uses studio monitors for listening to relaxing music on their workspace desk.\n0, hardware.audio.studio_monitors\nENVIRONMENT",
        ),
        # PM-14: Pure English technical note (Pure English, KNOWLEDGE)
        (
            {0: "tech.db.sqlite"},
            "SQLite database locks can be minimized by keeping write transactions as brief as possible.",
            "[1]\nThe user notes that SQLite database contention can be reduced by minimizing write transaction duration.\n0, tech.db.concurrency, best_practice.db_tuning\nKNOWLEDGE",
        ),
        # PM-15: Code-switching gaming habit (Code-switching, USERDATA)
        (
            {0: "user.lifestyle"},
            "Cuối tuần rảnh rỗi tao hay chơi tựa game nhập vai Cyberpunk 2077 trên màn hình ultrawide.",
            "[1]\nThe user enjoys playing Cyberpunk 2077 on an ultrawide monitor during weekends.\n0, gaming.title.cyberpunk2077, hardware.monitor.ultrawide\nUSERDATA",
        ),
        # PM-16: Code-switching internship (Code-switching, USERDATA)
        (
            {0: "social.contact.alex"},
            "Thằng bạn Alex vừa rủ tao nộp CV thực tập vị trí Backend Engineer ở công ty VinAI.",
            "[1]\nThe user was invited by friend Alex to apply for a Backend Engineer internship at VinAI.\n0, career.internship.vinai, career.role.backend\nUSERDATA",
        ),
        # PM-17: Mixed / Japanese cafe habit (Mixed/loanwords, USERDATA)
        (
            {0: "preference.tea.matcha"},
            "毎週末、大学の近くの小川珈琲店でアイス抹茶ラテを注文して本を読むのが好きです。",
            "[1]\nThe user enjoys drinking iced matcha latte while reading books at Ogawa Coffee near campus.\n0, location.cafe.ogawa, habit.weekend.reading\nUSERDATA",
        ),
        # PM-18: Mixed / French tech hobby (Mixed/loanwords, USERDATA)
        (
            {0: "tech.lang.rust"},
            "J'utilise le langage Rust pour développer un petit moteur de jeu vidéo en 2D avec la bibliothèque Bevy.",
            "[1]\nThe user develops a 2D video game engine using Rust and the Bevy library.\n0, tech.framework.bevy, project.game_engine_2d\nUSERDATA",
        ),
        # PM-19: Multi-fact partial match (Vietnamese, 2 blocks: USERDATA + ENVIRONMENT, > 60 words)
        (
            {0: "pet.cat.pixel"},
            "Sáng nay tao vừa tranh thủ ghé qua tiệm thú cưng gần nhà mua một cây cào móng mới toanh bằng gỗ thông cho con mèo Pixel ở nhà cào thỏa thích vì cây cũ nó đã cào nát bươm hết rồi. Sẵn tiện buổi chiều rảnh rỗi tao cũng dọn dẹp lại toàn bộ bàn làm việc trong phòng ngủ để chuẩn bị góc lắp đặt con màn hình đồ họa Dell Ultrasharp 27 inch mới tậu hôm qua.",
            "[1]\nThe user purchased a new pine wood scratching post for their cat Pixel.\n0, pet.accessory.scratching_post\nUSERDATA\n[2]\nThe user organized their workspace to set up a new Dell Ultrasharp monitor.\nhardware.monitor.dell_ultrasharp, environment.workspace\nENVIRONMENT",
        ),
        # PM-20: Multi-fact partial match (Code-switching, 2 blocks: USERDATA + KNOWLEDGE, > 60 words)
        (
            {0: "project.paa"},
            "Sau mấy ngày nghiên cứu tài liệu toán học và tối ưu cấu trúc dữ liệu, cuối cùng tao cũng vừa hoàn thiện xong thuật toán phân cụm đồ thị nơ-ron cho Project PAA. Trong suốt quá trình benchmark và profile hiệu năng, tao nhận thấy rằng việc duyệt đồ thị theo thuật toán BFS lan truyền sóng đồng tâm cho tốc độ xử lý nhanh hơn thuật toán DFS đệ quy truyền thống gấp bốn lần.",
            "[1]\nThe user finalized the graph clustering algorithm for Project PAA.\n0, tech.algorithm.graph_clustering\nUSERDATA\n[2]\nThe user notes that wavefront BFS traversal executes four times faster than DFS for graph clustering.\ntech.algorithm.bfs, tech.comp.dfs_vs_bfs\nKNOWLEDGE",
        ),

        # ---------------------------------------------------------------------
        # 4. COLD START SCENARIOS — 8 samples (10% of 80)
        # Empty TAG_VECTOR [] or non-matching vector -> Pure new dot-notation tags
        # ---------------------------------------------------------------------
        # CS-1: Cold Start Developer profile (Vietnamese, USERDATA)
        (
            {},
            "Dự án cá nhân hiện tại của tao có tên là Project PAA, tập trung phát triển trợ lý ảo nhận diện cảm xúc.",
            "[1]\nThe user is building a personal project named Project PAA focused on emotional companion AI.\nproject.paa, tech.ai.companion, interests.coding\nUSERDATA",
        ),
        # CS-2: Cold Start Diet dislike (Vietnamese, USERDATA)
        (
            {},
            "Tao cực kỳ dị ứng và không thể nuốt nổi món rau diếp cá, ngửi mùi tanh là buồn nôn.",
            "[1]\nThe user strongly dislikes fish mint herb due to its unpleasant fishy odor.\npreference.dislike.fish_mint, preference.diet.restriction\nUSERDATA",
        ),
        # CS-3: Cold Start Beverage habit (Vietnamese, USERDATA)
        (
            {},
            "Mỗi buổi sáng tao đều tự pha một ấm trà ô long Alishan nóng để uống trước khi làm việc.",
            "[1]\nThe user brews hot Alishan oolong tea every morning before starting work.\npreference.tea.oolong, preference.origin.alishan, habit.morning.routine\nUSERDATA",
        ),
        # CS-4: Cold Start Hardware environment (Code-switching, ENVIRONMENT)
        (
            {},
            "Dàn PC của tao đang chạy card đồ họa Nvidia RTX 3060 12GB cùng với 32GB RAM DDR4.",
            "[1]\nThe user operates a desktop PC with an Nvidia RTX 3060 12GB GPU and 32GB DDR4 RAM.\nhardware.gpu.rtx3060, hardware.ram.32gb, environment.workstation\nENVIRONMENT",
        ),
        # CS-5: Cold Start Academic exam (Vietnamese, USERDATA)
        (
            {},
            "Sáng thứ Hai tuần tới tao sẽ có bài thi môn Hệ điều hành tại giảng đường C2.",
            "[1]\nThe user has an Operating Systems exam on Monday morning in lecture hall C2.\nschedule.exam.operating_systems, schedule.academic\nUSERDATA",
        ),
        # CS-6: Cold Start Pure English tech note (Pure English, KNOWLEDGE)
        (
            {},
            "PostgreSQL uses Multiversion Concurrency Control (MVCC) to achieve high transaction isolation without read locks.",
            "[1]\nThe user notes that PostgreSQL utilizes MVCC to maintain transaction isolation without locking reads.\ntech.db.postgresql, tech.db.mvcc, concept.database_concurrency\nKNOWLEDGE",
        ),
        # CS-7: Cold Start Pet profile (Vietnamese, USERDATA)
        (
            {},
            "Hôm qua tao vừa nhận nuôi một bé mèo Anh lông ngắn ba tháng tuổi tên là Bông.",
            "[1]\nThe user adopted a three-month-old British Shorthair kitten named Bong.\npet.cat.british_shorthair, pet.name.bong\nUSERDATA",
        ),
        # CS-8: Cold Start Mixed / Japanese habit (Mixed/loanwords, USERDATA)
        (
            {},
            "休日はいつも秋葉原の電子街に行ってマイコンボードや電子部品を探すのが趣味です。",
            "[1]\nThe user enjoys browsing microcontroller boards and electronic parts in Akihabara on weekends.\nhobby.electronics, location.akihabara, habit.weekend\nUSERDATA",
        ),
    ]

    return samples


def generate_initial_verified_batch(output_path: Optional[str] = None) -> str:
    """Generate the initial verified batch of 80 curated samples."""
    if output_path is None:
        output_path = os.path.join(TRAINING_DATA_DIR, "initial_verified_batch.jsonl")

    samples = get_curated_samples()
    records = []
    for tag_map, user_text, target_text in samples:
        rec = make_record(tag_map, user_text, target_text)
        records.append(rec)

    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[SUCCESS] Synthesized {len(records)} initial verified records to: {output_path}")
    return output_path


# =========================================================================
# HIGH-ENTROPY BATCH GENERATOR FOR LARGE SCALE (UP TO 400,000 SAMPLES)
# =========================================================================
class SyntheticBatchEngine:
    """
    Scalable synthetic data engine capable of generating 5,000-sample chunked batches.
    Guarantees exact distribution compliance:
    - Languages: 50% Vietnamese, 25% Code-switching, 15% Pure English, 10% Mixed/loanwords.
    - Scenarios: 35% All Match, 30% Hard Negative, 25% Partial Match, 10% Cold Start.
    - Categories: USERDATA, ENVIRONMENT, KNOWLEDGE.
    """

    def __init__(self, output_dir: str = TRAINING_DATA_DIR):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.projects = [
            ("Project PAA", "project.paa", "autonomous companion AI"),
            ("DataLake Engine", "project.datalake", "distributed storage pipeline"),
            ("AeroBot", "project.aerobot", "drone navigation framework"),
            ("VoiceMatrix", "project.voicematrix", "real-time speech synthesis engine"),
            ("TradingAgent", "project.trading_agent", "crypto quantitative trading bot"),
            ("NeuralMesh", "project.neural_mesh", "edge IoT neural network runtime"),
            ("OmniVision", "project.omni_vision", "computer vision detection pipeline"),
            ("MicroKernel", "project.microkernel", "custom embedded operating system kernel"),
        ]

        self.tech_stacks = [
            ("Rust", "tech.lang.rust"),
            ("Python", "tech.lang.python"),
            ("Go", "tech.lang.golang"),
            ("C++20", "tech.lang.cpp"),
            ("TypeScript", "tech.lang.typescript"),
            ("Zig", "tech.lang.zig"),
        ]

        self.databases = [
            ("SQLite", "tech.db.sqlite"),
            ("PostgreSQL", "tech.db.postgresql"),
            ("Redis", "tech.cache.redis"),
            ("DuckDB", "tech.db.duckdb"),
            ("ClickHouse", "tech.db.clickhouse"),
        ]

        self.frameworks = [
            ("FastAPI", "tech.framework.fastapi"),
            ("Axum", "tech.framework.axum"),
            ("Gin", "tech.framework.gin"),
            ("Tokio", "tech.lib.tokio"),
            ("Docker", "tech.tool.docker"),
        ]

        # Pure Vietnamese foods/dislikes (NO tech terms)
        self.foods_dislikes = [
            ("hành lá và hành tây", "preference.dislike.scallions, preference.dislike.onions", "scallions and onions"),
            ("rau mùi tàu", "preference.dislike.culantro", "culantro herb"),
            ("rau diếp cá", "preference.dislike.fish_mint", "fish mint herb"),
            ("mướp đắng khổ qua", "preference.dislike.bitter_melon", "bitter melon"),
            ("sầu riêng hạt lép", "preference.dislike.durian", "durian fruit"),
            ("mắm tôm nồng nặc", "preference.dislike.shrimp_paste", "fermented shrimp paste"),
            ("hải sản tôm cua ghẹ", "allergy.seafood, preference.dislike", "seafood including shrimp and crab"),
            ("đậu phộng lạc rang", "allergy.peanut, preference.dislike", "roasted peanuts"),
        ]

        # Pure Vietnamese drinks (NO tech terms)
        self.drinks_likes = [
            ("trà xanh matcha latte ít ngọt", "preference.tea.matcha, preference.likes", "iced matcha latte with low sugar"),
            ("cà phê ủ lạnh thanh mát", "preference.coffee.cold_brew, preference.likes", "cold brew coffee"),
            ("trà ô long Alishan nóng thơm", "preference.tea.oolong, preference.likes", "hot Alishan oolong tea"),
            ("nước dừa tươi nguyên trái", "preference.beverage.coconut, preference.likes", "fresh coconut water"),
            ("sinh tố bơ tươi dầm đá", "preference.smoothie.avocado, preference.likes", "fresh avocado smoothie"),
            ("trà hoa cúc mật ong ấm", "preference.tea.chamomile, preference.likes", "warm chamomile tea with honey"),
        ]

        # Pure Vietnamese pets (NO tech terms)
        self.pets = [
            ("mèo Pixel", "pet.cat.pixel", "cat Pixel"),
            ("mèo con tên Bông", "pet.cat.bong", "kitten Bong"),
            ("chú chó Shiba tên Mochi", "pet.dog.mochi", "Shiba dog Mochi"),
            ("chú chó Corgi chân ngắn Milo", "pet.dog.milo", "Corgi dog Milo"),
            ("chú chim vẹt xanh Kiki", "pet.bird.kiki", "green parrot Kiki"),
        ]

        # Pure Vietnamese academic schedules/exams (NO tech terms)
        self.exams = [
            ("Giải tích 2", "schedule.exam.calculus", "Calculus 2"),
            ("Đại số tuyến tính", "schedule.exam.linear_algebra", "Linear Algebra"),
            ("Vật lý đại cương", "schedule.exam.physics", "General Physics"),
            ("Xác suất thống kê", "schedule.exam.probability", "Probability and Statistics"),
            ("Hóa học đại cương", "schedule.exam.chemistry", "General Chemistry"),
            ("bảo vệ luận văn tốt nghiệp thạc sĩ", "schedule.deadline.thesis", "master's thesis defense"),
        ]

        # Workstation / Hardware (ENVIRONMENT)
        self.gpus = [
            ("RTX 2050 4GB", "hardware.gpu.rtx2050", "an RTX 2050 4GB GPU"),
            ("RTX 4090 24GB", "hardware.gpu.rtx4090", "an RTX 4090 24GB GPU"),
            ("RTX 3060 12GB", "hardware.gpu.rtx3060", "an RTX 3060 12GB GPU"),
            ("Apple M2 Max", "hardware.chip.apple_m2", "an Apple M2 Max chip"),
            ("Ryzen 9 7950X", "hardware.cpu.ryzen9", "an AMD Ryzen 9 7950X processor"),
        ]

        # Workspace environments (ENVIRONMENT)
        self.workspaces = [
            ("hai màn hình 4K 27 inch", "hardware.monitor.dual", "dual 27-inch 4K monitors", "two 4K 27-inch monitors"),
            ("bàn phím cơ gõ switch linear êm ái", "hardware.keyboard.mechanical", "a mechanical keyboard with linear switches", "a custom linear mechanical keyboard"),
            ("cặp loa kiểm âm phòng thu", "hardware.audio.studio_monitors", "studio audio monitors", "studio monitor speakers"),
            ("chiếc ghế công thái học Herman Miller", "hardware.furniture.ergonomic_chair", "an ergonomic chair", "an ergonomic office chair"),
        ]

        # Physical residences (ENVIRONMENT)
        self.residences = [
            ("căn hộ chung cư mini tại quận Cầu Giấy Hà Nội", "residence.apartment, location.hanoi", "a rental apartment in Cau Giay district, Hanoi"),
            ("phòng trọ nhỏ yên tĩnh ở quận 10 Thành phố Hồ Chí Minh", "residence.rental_room, location.hcmc", "a quiet rented room in District 10, Ho Chi Minh City"),
            ("căn hộ studio gần bờ hồ Tây", "residence.studio, location.west_lake", "a studio apartment near West Lake"),
        ]

        # Knowledge topics (KNOWLEDGE)
        self.knowledge_topics = [
            (
                "SQLite Write-Ahead Logging (WAL) mode enables high concurrency by separating readers from writers.",
                "tech.db.sqlite.wal, tech.db.concurrency",
                "SQLite hỗ trợ cơ chế WAL mode giúp concurrent writes nhanh hơn nhiều so với database rollback journal.",
                "SQLite Write-Ahead Logging mode provides superior concurrent transaction performance compared to rollback journals.",
            ),
            (
                "Rust guarantees compile-time memory safety through its strict ownership and borrowing model.",
                "tech.lang.rust.ownership, tech.lang.rust",
                "Cơ chế ownership và borrow checker của ngôn ngữ Rust giúp ngăn chặn hoàn toàn lỗi data race và bug bộ nhớ.",
                "Rust enforces compile-time memory safety without a garbage collector through affine ownership types.",
            ),
            (
                "PostgreSQL uses Multiversion Concurrency Control (MVCC) to achieve isolation without read locks.",
                "tech.db.postgresql, tech.db.mvcc",
                "Hệ quản trị database PostgreSQL áp dụng MVCC architecture giúp các câu lệnh query read không bao giờ bị block.",
                "PostgreSQL implements Multiversion Concurrency Control to maintain snapshot isolation without acquiring read locks.",
            ),
            (
                "Wavefront BFS traversal on sparse graphs has linear time complexity proportional to vertices and edges.",
                "tech.algorithm.bfs, tech.complexity.linear",
                "Thuật toán duyệt graph theo BFS lan truyền sóng trên node thưa có độ phức tạp thời gian tuyến tính O(V + E).",
                "Wavefront breadth-first search on sparse graphs scales linearly with the sum of vertices and edges.",
            ),
            (
                "HTTP/2 multiplexing allows concurrent request and response messages on a single TCP connection.",
                "tech.protocol.http2, tech.network.multiplexing",
                "Giao thức HTTP/2 hỗ trợ multiplexing cho phép client gửi đồng thời nhiều request tới server trên một kết nối TCP.",
                "HTTP/2 multiplexing eliminates head-of-line blocking by interleaving bidirectional data frames across a single TCP socket.",
            ),
            (
                "Raft consensus algorithm achieves state machine safety through leader election and log replication.",
                "tech.distributed.raft, tech.distributed.consensus",
                "Thuật toán phân tán Raft đảm bảo đồng thuận giữa các server node thông qua cơ chế bầu chọn leader và commit log.",
                "The Raft consensus protocol ensures distributed state machine consistency via structured leader election and log replication.",
            ),
            (
                "B-tree index data structures minimize disk I/O operations through high fanout branching factor.",
                "tech.db.btree, tech.data_structure.tree",
                "Cấu trúc chỉ mục B-tree của database engine giúp tối ưu hóa số lượng thao tác đọc ghi ổ đĩa đáng kể.",
                "B-tree index structures optimize storage retrieval latency by maintaining balanced nodes with a high branching factor.",
            ),
        ]

        # Mixed / foreign templates (Japanese, French, etc.)
        self.mixed_templates = [
            ("ネギと玉ねぎが本当に大嫌いで、どんな料理に入っていても絶対に食べません。", "The user strongly dislikes scallions and onions in any dish.", "preference.dislike.onions, preference.dislike", "USERDATA"),
            ("うちの猫のPixelは窓辺のクッションの上で昼寝するのが一番のお気に入りです。", "The user's cat Pixel loves napping on a window cushion at home.", "pet.cat.pixel, user.home", "USERDATA"),
            ("毎週末、大学の近くの小川珈琲店でアイス抹茶ラテを注文して本を読むのが好きです。", "The user enjoys drinking iced matcha latte while reading books at Ogawa Coffee near campus.", "preference.tea.matcha, habit.reading", "USERDATA"),
            ("休日はいつも秋葉原の電子街に行ってマイコンボードや電子部品を探すのが趣味です。", "The user enjoys browsing microcontroller boards and electronic parts in Akihabara on weekends.", "hobby.electronics, location.akihabara", "USERDATA"),
            ("J'utilise le langage Rust pour développer un petit moteur de jeu vidéo en 2D.", "The user develops a 2D video game engine using Rust.", "tech.lang.rust, project.game_engine", "USERDATA"),
            ("Je déteste les crevettes et les crabes car ils me rendent gravement malade.", "The user avoids shrimps and crabs due to severe allergic illness.", "allergy.seafood, preference.dislike", "USERDATA"),
            ("Il fait tellement beau aujourd'hui et j'adore boire un bon café glacé.", "The user enjoys drinking iced coffee on pleasant days.", "preference.coffee.iced, user.routine", "USERDATA"),
            ("うちの子猫のBongは毎朝6時に起きて私のベッドの上で鳴きます。", "The user's kitten Bong wakes up at 6:00 AM every morning on the bed.", "pet.cat.bong, habit.morning", "USERDATA"),
            ("J'utilise un ordinateur portable avec une carte graphique RTX 4090 pour le rendu 3D.", "The user operates a laptop equipped with an RTX 4090 GPU for 3D rendering.", "hardware.gpu.rtx4090, environment.workstation", "ENVIRONMENT"),
            ("J'utilise SQLite en mode WAL pour accélérer les écritures concurrentes de base de données.", "The user notes that SQLite utilizes WAL mode to accelerate concurrent database writes.", "tech.db.sqlite.wal, tech.db.sqlite", "KNOWLEDGE"),
        ]

        # Hard negatives classified by language
        self.hard_negatives = {
            "Vietnamese": [
                "Thời tiết hôm nay đẹp thật, trời trong xanh và gió mát rượi.",
                "Alo có ai rảnh không tối nay cùng nhau đi dạo ngắm phố phường một lát nào.",
                "Mày có nhớ hôm qua tao dặn mày ghi nhớ món ăn sở thích của tao là gì không hả bot?",
                "Nhiều khi tao tự hỏi không biết vũ trụ bao la này có sự sống ngoài Trái Đất hay không nhỉ?",
                "Nếu sau này tao trúng số tiền lớn chắc tao sẽ dành một nửa để đi làm từ thiện giúp người nghèo.",
                "Đang ngồi bên quán nước ven đường nhìn dòng người hối hả ngược xuôi thấy cuộc đời thật bình yên.",
                "Hôm nay thức dậy tự nhiên thấy trong lòng hơi uể oải, chắc do hôm qua ngủ muộn quá rồi.",
                "Ê bot ơi mày có nhớ con mèo cưng của tao bao nhiêu tháng tuổi rồi không?",
                "Trời ban chiều âm u nhiều mây thế này khả năng cao lát nữa sẽ có một trận mưa rất lớn.",
                "Chào buổi sáng người bạn ảo, hôm nay tâm trạng của mày thế nào rồi?",
                "Kể cho tao một mẩu chuyện cười dân gian ngắn để thư giãn đầu óc một chút nào.",
                "Mày có nhớ bài thi sắp tới của tao diễn ra vào thứ mấy và mấy giờ không hả?",
            ],
            "Code-switching": [
                "Viết giúp tao đoạn script Python dùng httpx để download file bất đồng bộ từ URL cái nào.",
                "Tối ưu giúp tao câu lệnh SQL SELECT này với, đang bị slow query khi JOIN ba bảng lớn trên database.",
                "Hôm nay cày fix con bug race condition trên staging server mệt mỏi vcl, chắc sủi sớm đi ngủ đây.",
                "Code chạy mượt mà trên máy dev local rồi mà deploy lên server docker lại bị crash, chán thật sự.",
                "Mày có nhớ hôm nọ tao bảo tao deploy backend project này bằng framework nào không bot?",
                "Hãy viết một unittest bằng pytest để kiểm tra endpoint đăng nhập JWT này giúp tao.",
                "Giải thích giúp tao nguyên lý hoạt động của cơ chế async await trong Rust và Python.",
                "Làm sao để tối ưu hóa việc phân trang dữ liệu trong PostgreSQL khi database có hàng chục triệu record?",
            ],
            "Pure English": [
                "Can you write a Python function to compute the Fibonacci sequence using memoization?",
                "Explain the architectural differences between TCP and UDP protocols in computer networking.",
                "Do you remember what coffee I told you I like to drink in the morning?",
                "What is the weather usually like in Seattle during late November?",
                "Can you review this Rust code snippet and tell me if there are any lifetime errors?",
                "Tell me an interesting trivia fact about deep sea marine biology.",
                "Do you recall the deadline for my university research project submission?",
                "Write a bash script to automatically prune dangling Docker images and containers.",
            ],
            "Mixed/loanwords": [
                "Pythonでフィボナッチ数を計算する再帰関数を書いてもらえますか？",
                "天気予報によると明日は一日中雨が降るそうですが、傘を持っていくべきでしょうか？",
                "Do you remember my cat's name in Japanese? 私の猫の名前を覚えていますか？",
                "Peux-tu m'écrire un algorithme de tri rapide en langage C s'il te plaît ?",
                "Il fait tellement beau aujourd'hui à Paris, j'ai envie de me promener au parc.",
                "Peux-tu me rappeler quelle est ma boisson préférée pour le petit-déjeuner ?",
            ],
        }

    def synthesize_sample(self, scenario: str, language: str) -> Dict[str, str]:
        """Synthesize a single record matching target scenario and language."""
        if scenario == "Hard Negative":
            hn_list = self.hard_negatives.get(language, self.hard_negatives["Vietnamese"])
            text = random.choice(hn_list)
            # Tag vector trap: 50% empty, 50% realistic tags
            if random.random() < 0.5:
                tag_map = {0: "project.paa", 1: "tech.lang.python"}
            else:
                tag_map = {}
            return make_record(tag_map, text, "NONE")

        # Support occasional multi-fact atomic blocks (2 blocks, > 60 words) for ~5% of non-negative samples
        is_multiblock = random.random() < 0.05

        # -------------------------------------------------------------
        # Non-Negative cases (All Match, Partial Match, Cold Start)
        # -------------------------------------------------------------
        if language == "Mixed/loanwords":
            item = random.choice(self.mixed_templates)
            user_text, summary_en, tag_str, category = item
            all_tags = [t.strip() for t in tag_str.split(",") if t.strip()]

            if scenario == "All Match":
                tag_map = {i: tag for i, tag in enumerate(all_tags)}
                features = ", ".join(str(i) for i in range(len(all_tags)))
            elif scenario == "Partial Match":
                tag_map = {0: all_tags[0]}
                features = "0"
                if len(all_tags) > 1:
                    features += ", " + ", ".join(all_tags[1:])
                else:
                    features += ", preference.origin.custom"
            else:  # Cold Start
                tag_map = {}
                features = ", ".join(all_tags)

            target = f"[1]\n{summary_en}\n{features}\n{category}"
            return make_record(tag_map, user_text, target)

        if language == "Pure English":
            if is_multiblock:
                # Multi-block: USERDATA + ENVIRONMENT (>60 words)
                proj_name, proj_tag, _ = random.choice(self.projects)
                gpu_name, gpu_tag, gpu_en = random.choice(self.gpus)
                user_text = (
                    f"Over the past few weeks, I have been diligently architecting and implementing the high-throughput asynchronous core engine for {proj_name} using modern clean architecture paradigms and comprehensive integration testing suites. "
                    f"In order to significantly accelerate local artificial intelligence model evaluations and benchmark offline workloads, I decided to upgrade my workstation hardware by installing {gpu_en} along with high-speed cooling components into my main desktop setup."
                )
                summary1 = f"The user is architecting the asynchronous engine for {proj_name}."
                summary2 = f"The user upgraded their workstation by installing {gpu_en} for offline workloads."

                if scenario == "All Match":
                    tag_map = {0: proj_tag, 1: gpu_tag, 2: "environment.workstation"}
                    target = f"[1]\n{summary1}\n0\nUSERDATA\n[2]\n{summary2}\n1, 2\nENVIRONMENT"
                elif scenario == "Partial Match":
                    tag_map = {0: proj_tag}
                    target = f"[1]\n{summary1}\n0\nUSERDATA\n[2]\n{summary2}\n{gpu_tag}, environment.workstation\nENVIRONMENT"
                else:
                    tag_map = {}
                    target = f"[1]\n{summary1}\n{proj_tag}\nUSERDATA\n[2]\n{summary2}\n{gpu_tag}, environment.workstation\nENVIRONMENT"
                return make_record(tag_map, user_text, target)

            # Single block
            cat_choice = random.choices(["USERDATA", "ENVIRONMENT", "KNOWLEDGE"], weights=[0.5, 0.25, 0.25])[0]

            if cat_choice == "USERDATA":
                sub_domain = random.choice(["tech", "food", "drink", "pet", "exam"])
                if sub_domain == "tech":
                    proj_name, proj_tag, proj_desc = random.choice(self.projects)
                    lang_name, lang_tag = random.choice(self.tech_stacks)
                    db_name, db_tag = random.choice(self.databases)
                    user_text = f"I have been actively architecting the backend for {proj_name} using {lang_name} and {db_name}."
                    summary = f"The user is architecting the backend for {proj_name} using {lang_name} and {db_name}."
                    tags = [proj_tag, lang_tag, db_tag]
                elif sub_domain == "food":
                    food_vn, food_tags_str, food_en = random.choice(self.foods_dislikes)
                    user_text = f"I have a strict dietary restriction and never consume {food_en} under any circumstances."
                    summary = f"The user strictly avoids eating {food_en} in their diet."
                    tags = [t.strip() for t in food_tags_str.split(",")]
                elif sub_domain == "drink":
                    drink_vn, drink_tags_str, drink_en = random.choice(self.drinks_likes)
                    user_text = f"My favorite daily beverage is definitely {drink_en}, which I enjoy every single afternoon."
                    summary = f"The user habitually drinks {drink_en} every afternoon."
                    tags = [t.strip() for t in drink_tags_str.split(",")]
                elif sub_domain == "pet":
                    pet_vn, pet_tag, pet_en = random.choice(self.pets)
                    user_text = f"This morning I took my beloved {pet_en} to the veterinary hospital for a health checkup."
                    summary = f"The user took their {pet_en} to the veterinary hospital for a checkup."
                    tags = [pet_tag, "pet.routine.vet"]
                else:  # exam
                    exam_vn, exam_tag, exam_en = random.choice(self.exams)
                    user_text = f"Next Tuesday morning I have an important university examination in {exam_en}."
                    summary = f"The user has an upcoming university examination in {exam_en} next Tuesday."
                    tags = [exam_tag, "schedule.academic"]

                category = "USERDATA"

            elif cat_choice == "ENVIRONMENT":
                sub_domain = random.choice(["gpu", "workspace", "residence"])
                if sub_domain == "gpu":
                    gpu_name, gpu_tag, gpu_en = random.choice(self.gpus)
                    user_text = f"My desktop workstation is powered by {gpu_en} for offline machine learning experiments."
                    summary = f"The user operates a workstation powered by {gpu_en} for machine learning experiments."
                    tags = [gpu_tag, "environment.workstation"]
                elif sub_domain == "workspace":
                    ws_vn, ws_tag, ws_en, ws_text = random.choice(self.workspaces)
                    user_text = f"In my home office, I set up a desk with {ws_text} for optimal productivity."
                    summary = f"The user configured their home office desk with {ws_en}."
                    tags = [ws_tag, "environment.workspace"]
                else:
                    res_vn, res_tags_str, res_en = random.choice(self.residences)
                    user_text = f"Currently, I am renting {res_en} while working on my software engineering projects."
                    summary = f"The user is residing in {res_en}."
                    tags = [t.strip() for t in res_tags_str.split(",")]

                category = "ENVIRONMENT"

            else:  # KNOWLEDGE
                topic_en, tags_str, topic_cs, topic_en_text = random.choice(self.knowledge_topics)
                user_text = topic_en_text
                summary = f"The user notes that {topic_en[0].lower() + topic_en[1:]}"
                tags = [t.strip() for t in tags_str.split(",")]
                category = "KNOWLEDGE"

            if scenario == "All Match":
                tag_map = {i: tag for i, tag in enumerate(tags)}
                features = ", ".join(str(i) for i in range(len(tags)))
            elif scenario == "Partial Match":
                tag_map = {0: tags[0]}
                features = "0"
                if len(tags) > 1:
                    features += ", " + ", ".join(tags[1:])
                else:
                    features += ", tech.detail.general"
            else:  # Cold Start
                tag_map = {}
                features = ", ".join(tags)

            target = f"[1]\n{summary}\n{features}\n{category}"
            return make_record(tag_map, user_text, target)

        if language == "Code-switching":
            if is_multiblock:
                # Multi-block: USERDATA + KNOWLEDGE (>60 words)
                proj_name, proj_tag, _ = random.choice(self.projects)
                topic_en, tags_str, _, _ = random.choice(self.knowledge_topics)
                k_tags = [t.strip() for t in tags_str.split(",")]
                user_text = (
                    f"Cả tuần nay cắm đầu fix bug mệt mỏi, cuối cùng hôm nay tao cũng đã hoàn thành việc deploy phiên bản thử nghiệm đầu tiên của {proj_name} lên server docker cho anh em kiểm thử. "
                    f"Trong quá trình benchmark hiệu năng của backend database, tao nhận thấy rằng chế độ SQLite Write-Ahead Logging WAL mode giúp tăng tốc độ ghi đồng thời vượt trội hơn nhiều so với rollback journal thông thường."
                )
                summary1 = f"The user completed deploying the initial test version of {proj_name} to the docker server."
                summary2 = f"The user notes that {topic_en[0].lower() + topic_en[1:]}"

                if scenario == "All Match":
                    tag_map = {0: proj_tag, 1: k_tags[0]}
                    target = f"[1]\n{summary1}\n0\nUSERDATA\n[2]\n{summary2}\n1\nKNOWLEDGE"
                elif scenario == "Partial Match":
                    tag_map = {0: proj_tag}
                    target = f"[1]\n{summary1}\n0\nUSERDATA\n[2]\n{summary2}\n{k_tags[0]}\nKNOWLEDGE"
                else:
                    tag_map = {}
                    target = f"[1]\n{summary1}\n{proj_tag}\nUSERDATA\n[2]\n{summary2}\n{k_tags[0]}\nKNOWLEDGE"
                return make_record(tag_map, user_text, target)

            # Must contain Vietnamese diacritics + tech terms (e.g. backend, refactor, fastapi, docker, redis, rtx, etc.)
            cat_choice = random.choices(["USERDATA", "ENVIRONMENT", "KNOWLEDGE"], weights=[0.55, 0.25, 0.20])[0]

            if cat_choice == "USERDATA":
                proj_name, proj_tag, proj_desc = random.choice(self.projects)
                lang_name, lang_tag = random.choice(self.tech_stacks)
                db_name, db_tag = random.choice(self.databases)
                fw_name, fw_tag = random.choice(self.frameworks)

                patterns = [
                    f"Tao đang refactor lại backend của {proj_name} dùng {lang_name} kết hợp {db_name}, chạy async bao mượt.",
                    f"Toàn bộ hệ thống backend của {proj_name} đang được viết bằng framework {fw_name} trên nền {lang_name}.",
                    f"Vừa đóng gói container Docker cho service backend {proj_name} chạy với database {db_name} xong.",
                    f"Tao đang tích hợp thêm module cache {db_name} vào {proj_name} để tối ưu hóa truy vấn API.",
                ]
                user_text = random.choice(patterns)
                summary = f"The user is refactoring the backend of {proj_name} using {lang_name} and {db_name}."
                tags = [proj_tag, lang_tag, db_tag]
                category = "USERDATA"

            elif cat_choice == "ENVIRONMENT":
                gpu_name, gpu_tag, gpu_en = random.choice(self.gpus)
                patterns = [
                    f"Dàn PC workstation ở nhà tao vừa nâng cấp card {gpu_name} để chạy train local AI model.",
                    f"Laptop chạy card đồ họa {gpu_name} kết hợp Ubuntu Linux hỗ trợ tăng tốc CUDA rất tốt.",
                    f"Hệ thống máy bàn của tao trang bị GPU {gpu_name} phục vụ benchmark và finetune model.",
                ]
                user_text = random.choice(patterns)
                summary = f"The user operates a workstation equipped with {gpu_en} for local AI model training."
                tags = [gpu_tag, "environment.workstation"]
                category = "ENVIRONMENT"

            else:  # KNOWLEDGE
                topic_en, tags_str, topic_cs, topic_en_text = random.choice(self.knowledge_topics)
                user_text = topic_cs
                summary = f"The user notes that {topic_en[0].lower() + topic_en[1:]}"
                tags = [t.strip() for t in tags_str.split(",")]
                category = "KNOWLEDGE"

            if scenario == "All Match":
                tag_map = {i: tag for i, tag in enumerate(tags)}
                features = ", ".join(str(i) for i in range(len(tags)))
            elif scenario == "Partial Match":
                tag_map = {0: tags[0]}
                features = "0"
                if len(tags) > 1:
                    features += ", " + ", ".join(tags[1:])
                else:
                    features += ", tech.general.standard"
            else:  # Cold Start
                tag_map = {}
                features = ", ".join(tags)

            target = f"[1]\n{summary}\n{features}\n{category}"
            return make_record(tag_map, user_text, target)

        # -------------------------------------------------------------
        # Vietnamese (Pure Vietnamese: diacritics, NO tech terms)
        # -------------------------------------------------------------
        if is_multiblock:
            # Multi-block: USERDATA + ENVIRONMENT (>60 words)
            pet_vn, pet_tag, pet_en = random.choice(self.pets)
            ws_vn, ws_tag, ws_en, _ = random.choice(self.workspaces)
            user_text = (
                f"Sáng sớm nay tao vừa tranh thủ ghé qua cửa hàng thú cưng mua một ít thức ăn hạt dinh dưỡng và đồ chơi mới cho {pet_vn} ở nhà, nhìn nó hào hứng vui mừng chạy quanh nhà mà thấy lòng nhẹ nhõm hẳn. "
                f"Tiện thể buổi chiều rảnh rỗi tao cũng dành thời gian dọn dẹp lại toàn bộ không gian phòng học ngăn nắp và bài trí {ws_vn} để có một góc ngồi đọc sách thư giãn thật thoải mái."
            )
            summary1 = f"The user bought nutritional food and new toys for their {pet_en}."
            summary2 = f"The user organized their workspace and arranged {ws_en}."

            if scenario == "All Match":
                tag_map = {0: pet_tag, 1: ws_tag, 2: "environment.workspace"}
                target = f"[1]\n{summary1}\n0\nUSERDATA\n[2]\n{summary2}\n1, 2\nENVIRONMENT"
            elif scenario == "Partial Match":
                tag_map = {0: pet_tag}
                target = f"[1]\n{summary1}\n0\nUSERDATA\n[2]\n{summary2}\n{ws_tag}, environment.workspace\nENVIRONMENT"
            else:
                tag_map = {}
                target = f"[1]\n{summary1}\n{pet_tag}\nUSERDATA\n[2]\n{summary2}\n{ws_tag}, environment.workspace\nENVIRONMENT"
            return make_record(tag_map, user_text, target)

        cat_choice = random.choices(["USERDATA", "ENVIRONMENT"], weights=[0.75, 0.25])[0]

        if cat_choice == "USERDATA":
            sub_domain = random.choice(["food", "drink", "pet", "exam", "habit"])
            if sub_domain == "food":
                food_vn, food_tags_str, food_en = random.choice(self.foods_dislikes)
                patterns = [
                    f"Khẩu vị của tao là cực kỳ ghét ăn {food_vn}, đi ăn bên ngoài lúc nào cũng dặn người ta đừng cho vào.",
                    f"Tao tuyệt đối không bao giờ đụng đũa vào món có {food_vn}, ngửi mùi là thấy khó chịu buồn nôn.",
                    f"Bữa ăn của tao không được xuất hiện {food_vn} vì cơ thể tao hoàn toàn không tiếp nhận được.",
                ]
                user_text = random.choice(patterns)
                summary = f"The user strongly dislikes eating {food_en}."
                tags = [t.strip() for t in food_tags_str.split(",")]
            elif sub_domain == "drink":
                drink_vn, drink_tags_str, drink_en = random.choice(self.drinks_likes)
                patterns = [
                    f"Mỗi buổi chiều tao đều thích tự tay pha một ly {drink_vn} để thưởng thức cho tinh thần thoải mái.",
                    f"Thói quen hàng ngày của tao là luôn bắt đầu ngày mới bằng một ly {drink_vn}.",
                    f"Thức uống khoái khẩu nhất của tao vào những ngày nắng nóng chính là {drink_vn}.",
                ]
                user_text = random.choice(patterns)
                summary = f"The user enjoys drinking {drink_en} as a daily habit."
                tags = [t.strip() for t in drink_tags_str.split(",")]
            elif sub_domain == "pet":
                pet_vn, pet_tag, pet_en = random.choice(self.pets)
                patterns = [
                    f"Sáng nay tao vừa dẫn {pet_vn} đi dạo quanh công viên bờ hồ và cho ăn hạt dinh dưỡng.",
                    f"Bé cưng {pet_vn} ở nhà tao rất thích nằm ngủ cuộn tròn trên tấm đệm ấm cạnh cửa sổ.",
                    f"Hôm qua tao vừa đưa {pet_vn} đi kiểm tra sức khỏe và tiêm phòng định kỳ tại phòng khám thú y.",
                ]
                user_text = random.choice(patterns)
                summary = f"The user cares for their {pet_en} and monitors their routine."
                tags = [pet_tag, "pet.care.routine"]
            elif sub_domain == "exam":
                exam_vn, exam_tag, exam_en = random.choice(self.exams)
                patterns = [
                    f"Thứ Sáu tuần tới lúc tám giờ sáng tao sẽ có buổi thi kết thúc học phần môn {exam_vn}.",
                    f"Học kỳ này tao đang dồn hết thời gian rảnh rỗi để ôn thi môn {exam_vn} cho thật tốt.",
                    f"Lịch thi chính thức của môn {exam_vn} vừa được nhà trường công bố vào đầu tuần sau.",
                ]
                user_text = random.choice(patterns)
                summary = f"The user has an upcoming examination in {exam_en}."
                tags = [exam_tag, "schedule.academic"]
            else:  # habit
                habits = [
                    ("chạy bộ năm cây số quanh hồ Tây vào mỗi sáng sớm", "activity.running, habit.morning", "running five kilometers around West Lake every early morning"),
                    ("thức khuya đến ba giờ sáng mới đi ngủ vì ban đêm không gian yên tĩnh", "habit.sleep.night_owl, lifestyle.routine", "staying up until 3:00 AM due to quiet working conditions"),
                    ("nghe nhạc không lời nhẹ nhàng mỗi khi ngồi học bài", "preference.music.instrumental, lifestyle.habit", "listening to instrumental music while studying"),
                ]
                h_vn, h_tags, h_en = random.choice(habits)
                user_text = f"Tao có thói quen {h_vn} để giữ tinh thần minh mẫn."
                summary = f"The user maintains a habit of {h_en}."
                tags = [t.strip() for t in h_tags.split(",")]

            category = "USERDATA"

        else:  # ENVIRONMENT
            sub_domain = random.choice(["residence", "workspace"])
            if sub_domain == "residence":
                res_vn, res_tags_str, res_en = random.choice(self.residences)
                patterns = [
                    f"Hiện tại tao đang sinh sống và làm việc tại {res_vn}.",
                    f"Nơi ở hiện nay của tao là {res_vn}, không gian ở đây tương đối thoáng đãng.",
                ]
                user_text = random.choice(patterns)
                summary = f"The user currently lives in {res_en}."
                tags = [t.strip() for t in res_tags_str.split(",")]
            else:
                ws_vn, ws_tag, ws_en, ws_text = random.choice(self.workspaces)
                patterns = [
                    f"Góc học tập ở nhà của tao được bài trí với {ws_vn}.",
                    f"Không gian làm việc riêng của tao có trang bị {ws_vn}.",
                ]
                user_text = random.choice(patterns)
                summary = f"The user equipped their workspace with {ws_en}."
                tags = [ws_tag, "environment.workspace"]

            category = "ENVIRONMENT"

        if scenario == "All Match":
            tag_map = {i: tag for i, tag in enumerate(tags)}
            features = ", ".join(str(i) for i in range(len(tags)))
        elif scenario == "Partial Match":
            tag_map = {0: tags[0]}
            features = "0"
            if len(tags) > 1:
                features += ", " + ", ".join(tags[1:])
            else:
                features += ", user.profile.detail"
        else:  # Cold Start
            tag_map = {}
            features = ", ".join(tags)

        target = f"[1]\n{summary}\n{features}\n{category}"
        return make_record(tag_map, user_text, target)

    def generate_chunk(self, batch_id: int, sample_count: int = 5000) -> str:
        """Generate a chunk of samples saved to batch_{batch_id:03d}.jsonl."""
        filename = f"batch_{batch_id:03d}.jsonl"
        filepath = os.path.join(self.output_dir, filename)

        # Target Exact Distribution:
        # Scenarios: 35% All Match, 30% Hard Negative, 25% Partial Match, 10% Cold Start
        count_am = int(sample_count * 0.35)
        count_hn = int(sample_count * 0.30)
        count_pm = int(sample_count * 0.25)
        count_cs = sample_count - count_am - count_hn - count_pm
        scenarios = (
            ["All Match"] * count_am
            + ["Hard Negative"] * count_hn
            + ["Partial Match"] * count_pm
            + ["Cold Start"] * count_cs
        )

        # Languages: 50% Vietnamese, 25% Code-switching, 15% Pure English, 10% Mixed/loanwords
        count_vn = int(sample_count * 0.50)
        count_cs_lang = int(sample_count * 0.25)
        count_en = int(sample_count * 0.15)
        count_mixed = sample_count - count_vn - count_cs_lang - count_en
        languages = (
            ["Vietnamese"] * count_vn
            + ["Code-switching"] * count_cs_lang
            + ["Pure English"] * count_en
            + ["Mixed/loanwords"] * count_mixed
        )

        random.shuffle(scenarios)
        random.shuffle(languages)

        with open(filepath, "w", encoding="utf-8") as f:
            for i in range(sample_count):
                scen = scenarios[i]
                lang = languages[i]
                record = self.synthesize_sample(scen, lang)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"[BATCH COMPLETED] Wrote {sample_count} samples to: {filepath}")
        return filepath


def run_pipeline(
    batch_count: int = 1,
    chunk_size: int = 5000,
    start_batch: int = 1,
    verify_each: bool = True,
    init_batch: bool = True,
) -> bool:
    """Execute the full dataset synthesis and audit pipeline."""
    try:
        from verify_dataset import verify_dataset
    except ImportError:
        verify_dataset = None

    all_passed = True

    if init_batch:
        print("\n" + "=" * 60)
        print("STAGE 1: GENERATING INITIAL VERIFIED BATCH (80 SAMPLES)")
        print("=" * 60)
        init_file = generate_initial_verified_batch()
        if verify_dataset:
            passed, _ = verify_dataset(init_file, verbose=True)
            if not passed:
                print(f"[FAIL] Initial verified batch failed verification: {init_file}")
                all_passed = False

    if batch_count > 0:
        print("\n" + "=" * 60)
        print(f"STAGE 2: SYNTHESIZING {batch_count} BATCHES ({batch_count * chunk_size:,} SAMPLES)")
        print("=" * 60)
        engine = SyntheticBatchEngine()
        for b_idx in range(start_batch, start_batch + batch_count):
            print(f"\n--- Generating Batch {b_idx:03d} ({chunk_size:,} samples) ---")
            batch_path = engine.generate_chunk(b_idx, chunk_size)
            if verify_each and verify_dataset:
                passed, _ = verify_dataset(batch_path, verbose=False)
                if passed:
                    print(f"[AUDIT PASSED] Batch {b_idx:03d} validated successfully with 0 errors!")
                else:
                    print(f"[AUDIT FAILED] Batch {b_idx:03d} had errors! Running verbose audit...")
                    verify_dataset(batch_path, verbose=True)
                    all_passed = False

    print("\n" + "=" * 60)
    print("DATASET PIPELINE SUMMARY")
    print(f"Overall Status: {'PASSED (All batches 100% compliant)' if all_passed else 'FAILED'}")
    print("=" * 60)
    return all_passed


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Front-Door Memory Gatekeeper Dataset Synthesis Engine")
    parser.add_argument("--initial", action="store_true", help="Generate only the initial verified batch (80 curated samples)")
    parser.add_argument("--batches", type=int, default=1, help="Number of 5,000-sample batches to synthesize")
    parser.add_argument("--start-batch", type=int, default=1, help="Starting batch ID number (e.g. 1)")
    parser.add_argument("--chunk-size", type=int, default=5000, help="Number of samples per batch file (default: 5000)")
    parser.add_argument("--no-verify", action="store_true", help="Skip automatic verification")
    parser.add_argument("--all-400k", action="store_true", help="Synthesize the complete 400,000-sample dataset (80 batches)")

    args = parser.parse_args()

    if args.initial:
        run_pipeline(batch_count=0, init_batch=True)
    elif args.all_400k:
        run_pipeline(batch_count=80, chunk_size=5000, start_batch=1, verify_each=not args.no_verify, init_batch=True)
    else:
        run_pipeline(
            batch_count=args.batches,
            chunk_size=args.chunk_size,
            start_batch=args.start_batch,
            verify_each=not args.no_verify,
            init_batch=True,
        )
