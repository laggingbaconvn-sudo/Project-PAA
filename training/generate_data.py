# -*- coding: utf-8 -*-
"""
training/generate_data.py — Synthetic Dataset Generator for Project PPA Gateway Model

Generates 3,000+ realistic Vietnamese conversational training samples
formatted for ChatML Supervised Fine-Tuning (SFT).

Domains:
  - user (~40%): Habits, schedule, exams, food preferences, coding quirks
  - environment (~20%): Friends, crush, teachers, social media
  - knowledge (~15%): Programming tips, algorithms, tech notes
  - self (~5%): Personality feedback, tone tuning
  - noise (~20%): Chitchat, trolling, math, greetings -> {"remember": false}
"""

import json
import os
import random
from datetime import datetime, timedelta

SYSTEM_PROMPT = (
    "You are the Gateway Engine. Analyze the conversation, extract normalized English features, "
    "decide the memory domain (user, environment, knowledge, self), or output remember: false."
)

OUTPUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.jsonl")

# ----------------- VOCABULARY & TEMPLATE COMPONENTS -----------------

TIMES = [
    ("2026-10-17 01:15, Saturday, late_night", "late_night"),
    ("2026-10-17 03:40, Saturday, late_night", "late_night"),
    ("2026-10-17 07:30, Saturday, early_morning", "morning"),
    ("2026-10-17 09:15, Saturday, early_morning", "morning"),
    ("2026-10-17 12:20, Saturday, afternoon", "afternoon"),
    ("2026-10-17 15:45, Saturday, afternoon", "afternoon"),
    ("2026-10-17 19:30, Saturday, evening", "evening"),
    ("2026-10-17 22:10, Saturday, evening", "evening"),
    ("2026-10-18 02:00, Sunday, late_night", "late_night"),
    ("2026-10-18 08:00, Sunday, early_morning", "morning"),
    ("2026-10-19 14:00, Monday, afternoon", "afternoon"),
    ("2026-10-20 23:50, Tuesday, late_night", "late_night"),
]

# 1. USER: Food & Drinks
FOOD_LIKES = [
    ("sushi cá hồi ở Tokyo Deli", "food.sushi", "User likes salmon sushi at Tokyo Deli."),
    ("bún bò Huế nhiều ớt sa tế", "food.bun_bo_hue", "User loves spicy Bun Bo Hue with chili satay."),
    ("cà phê muối Highlands ít đường", "drink.salted_coffee", "User prefers salted coffee with low sugar."),
    ("trà đào cam sả trân châu trắng", "drink.peach_tea", "User enjoys peach orange lemongrass tea with white pearls."),
    ("pizza phô mai viền xúc xích", "food.pizza", "User likes cheese crust sausage pizza."),
    ("cơm tấm sườn bì chả gần nhà", "food.com_tam", "User likes broken rice with pork chop near home."),
    ("lẩu Haidilao vị cà chua", "food.hotpot_haidilao", "User prefers tomato broth hotpot at Haidilao."),
    ("mì cay cấp độ 3 ăn vào lúc mưa", "food.spicy_noodles", "User enjoys level 3 spicy noodles on rainy days."),
    ("bánh mì chảo nhiều bơ pate", "food.banh_mi_chao", "User loves skillet bread with extra butter and pate."),
    ("matcha latte nóng vào sáng sớm", "drink.matcha_latte", "User likes hot matcha latte in the early morning."),
]

FOOD_DISLIKES = [
    ("ăn hành lá trong phở hay hủ tiếu", "preference.dislike.scallions", "User strongly hates scallions/green onions in food."),
    ("món ăn có rau mùi tàu hay ngò gai", "preference.dislike.cilantro", "User dislikes cilantro and culantro herbs."),
    ("uống đồ quá ngọt gắt, chỉ uống 30% đường", "preference.dislike.high_sugar", "User dislikes overly sweet drinks, prefers 30% sugar."),
    ("đồ cay nồng vì bị đau dạ dày", "preference.dislike.spicy", "User avoids excessively spicy food due to stomachache."),
    ("ăn mướp đắng khổ qua nhồi thịt", "preference.dislike.bitter_melon", "User hates bitter melon."),
    ("ăn hải sản tôm cua vì bị dị ứng nhẹ", "preference.allergy.seafood", "User has a mild allergy to seafood like shrimp and crab."),
    ("uống cà phê đen vì dễ bị say tim đập nhanh", "preference.dislike.black_coffee", "User avoids black coffee due to caffeine palpitations."),
]

# 2. USER: Coding & Tech Habits
CODING_HABITS = [
    ("thức đêm tầm 1-3h sáng vibe coding mới vào việc", "habit.coding.late_night", "User has a habit of late-night vibe coding between 1-3 AM."),
    ("khoái dùng Python với C++ giải bài tập thuật toán", "skill.programming.python_cpp", "User prefers using Python and C++ for competitive programming."),
    ("ghét làm giao diện CSS căn chỉnh flexbox vãi chưởng", "preference.dislike.css", "User despises CSS styling and flexbox alignment."),
    ("thích xài Neovim cấu hình Lua hơn là mở VSCode nặng nề", "tool.editor.neovim", "User prefers lightweight Neovim with Lua over heavy VSCode."),
    ("đang nghiên cứu LLM local chạy file GGUF lượng tử hóa", "interest.ai.local_llm", "User is researching local LLMs with quantized GGUF format."),
    ("thói quen vừa code vừa bật nhạc lofi synthwave không lời", "habit.music.lofi_coding", "User listens to instrumental lofi synthwave while programming."),
    ("mỗi lần code xong tính năng là phải commit git liền cho an tâm", "habit.git.frequent_commit", "User frequently commits git changes after finishing features."),
    ("khoái dùng Linux Ubuntu hơn là gõ PowerShell trên Windows", "preference.os.linux", "User prefers Linux Ubuntu terminal environment over Windows."),
]

# 3. USER: Exams & Deadlines
EXAM_EVENTS = [
    ("mai thi lý thuyết AI lúc 8h sáng, nhớ nhắc t thức dậy lúc 7h", "schedule.exam.ai", "User has an AI theory exam tomorrow at 8:00 AM, needs alarm at 7:00 AM."),
    ("hạn chót nộp đồ án Web là 23h59 tối chủ nhật này", "schedule.deadline.web_project", "User has a web project deadline at 23:59 this Sunday."),
    ("thứ 4 tuần sau phải lên báo cáo tiến độ môn Cơ sở dữ liệu", "schedule.report.database", "User must present database progress report next Wednesday."),
    ("vừa thi xong môn Giải tích 2, làm bài chắc được tầm 8 điểm", "history.exam.calculus", "User finished Calculus 2 exam and expects around an 8 score."),
    ("chuẩn bị thi vấn đáp tiếng Anh B1 vào cuối tháng này", "schedule.exam.english_b1", "User prepares for English B1 oral exam at the end of the month."),
    ("bị dí deadline môn Kiến trúc máy tính còn chưa gõ được dòng nào", "schedule.stress.comp_architecture", "User is stressed over computer architecture deadline with no progress yet."),
]

# 4. ENVIRONMENT: People & Contacts
PEOPLE_EVENTS = [
    ("thằng Nam bạn thân vừa tậu con phím cơ 4 củ gõ êm tai vl", "person.friend.nam", "Friend Nam bought a 4 million VND mechanical keyboard."),
    ("con Linh crush nhắn tin rủ mai đi uống cà phê lúc 3h chiều", "person.crush.linh", "Crush Linh invited user for coffee tomorrow at 3:00 PM."),
    ("thằng Hoàng rủ tối nay leo rank Valorant thâu đêm", "person.friend.hoang", "Friend Hoang invited user to play Valorant overnight tonight."),
    ("sếp ở cty thực tập khen cái script tự động hóa viết hôm qua", "person.work.boss", "Internship boss praised user's automation script written yesterday."),
    ("thầy Hùng dạy môn AI giảng bài nghiêm khắc nhưng kiến thức xịn", "person.teacher.hung_ai", "Teacher Hung teaches AI strictly with high quality content."),
    ("con bé My bạn cùng lớp mượn vở ghi chép môn Mạng máy tính", "person.classmate.my", "Classmate My borrowed user's computer networks notebook."),
    ("mẹ vừa gửi thùng trái cây với chả lụa ở quê lên cho ăn", "person.family.mom", "Mom sent fruit and pork sausage from hometown to user."),
]

# 5. KNOWLEDGE: Programming & Algorithms
KNOWLEDGE_FACTS = [
    ("thuật toán Dijkstra dùng priority queue tìm đường ngắn nhất độ phức tạp O((V+E)logV)", "concept.cs.dijkstra", "Dijkstra algorithm with priority queue has O((V+E)logV) time complexity."),
    ("chạy model GGUF Q4_K_M giúp tiết kiệm 50% RAM so với FP16 mà chất lượng suy giảm rất ít", "concept.ai.gguf_quantization", "Q4_K_M GGUF quantization saves 50% RAM compared to FP16 with minimal degradation."),
    ("phương trình hàm kích hoạt tanh: tanh(x) = (e^x - e^-x)/(e^x + e^-x) nén giá trị về -1 đến 1", "concept.math.activation_tanh", "Hyperbolic tangent tanh activation formula compresses values to [-1, 1] range."),
    ("lệnh git cherry-pick cho phép bốc đúng 1 commit cụ thể từ nhánh khác gộp vào nhánh hiện tại", "concept.git.cherry_pick", "Git cherry-pick applies a specific commit from another branch to the current branch."),
    ("trong SQLite bật PRAGMA journal_mode = WAL giúp tăng tốc độ ghi dữ liệu đồng thời gấp nhiều lần", "concept.database.sqlite_wal", "Enabling PRAGMA journal_mode = WAL in SQLite substantially boosts concurrent write speeds."),
]

# 6. SELF: Persona Feedback & Tone
SELF_FEEDBACK = [
    ("nói chuyện xưng tao mày với t đi cho thân thiện, đừng xưng hô bạn tôi nghe xa cách", "persona.tone.informal", "User requested bot to use informal 'tao-mày' pronouns for friendlier tone."),
    ("trả lời ngắn gọn súc tích thôi, đừng giải thích dài dòng như văn mẫu", "persona.style.concise", "User instructed bot to keep replies concise and avoid essay-like text."),
    ("khi t than mệt thì cứ cà khịa vài câu cho vui chứ đừng an ủi sến sẩm quá", "persona.behavior.playful_banter", "User prefers playful teasing over overly sentimental comfort when venting."),
    ("lần sau nhớ nhắc t deadline sớm hơn 1 tiếng để kịp chuẩn bị", "persona.duty.early_reminder", "User wants bot to remind about deadlines 1 hour earlier."),
]

# 7. NOISE / CHITCHAT: Should output {"remember": false}
CHITCHAT_TURNS = [
    ("Ê bot, 1 + 1 bằng mấy?", "1 + 1 = 2 chứ mấy ba."),
    ("Alo alo có đó không con bot?", "Có t đây, réo gì thế bro?"),
    ("Hôm nay trời đẹp nhờ.", "Ừ công nhận, mát mẻ thích hợp đi ngủ."),
    ("Thủ đô của nước Pháp là gì thế?", "Là Paris nhé."),
    ("Mày tên là gì thế?", "T là Luna, trợ lý ảo của mày chứ ai."),
    ("Chán quá chẳng biết làm gì hết trơn.", "Bật máy lên code hoặc mở game leo vài ván rank đi."),
    ("Mày ngủ chưa con lợn?", "T là AI thì ngủ nghê gì, mày chưa ngủ à?"),
    ("100 nhân 25 bằng bao nhiêu?", "Bằng 2500 nhé."),
    ("Hát cho tao nghe một bài xem nào.", "T hát bằng chữ sợ mày điếc tai mất :)))"),
    ("Mày thấy tao đẹp trai không?", "Tự tin là tốt, nhưng đừng ảo tưởng quá nha bro!"),
    ("Tạm biệt nhé đi ngủ đây.", "G9, ngủ ngon mơ đẹp mai dậy đúng giờ nhé."),
    ("Cười ỉa luôn á trời.", "Gặp chuyện gì vui kể nghe ké coi."),
    ("OK t hiểu rồi.", "Oke bro, cần gì cứ ới t."),
    ("Bye bye.", "Bai m, hẹn gặp lại!"),
    ("Tối nay ăn gì ngon nhờ?", "Làm bát mì tôm thêm quả trứng hoặc đặt gà rán đi."),
    ("Haha con bot này khôn phết.", "Khen thừa, t mà lị :D"),
    ("Mệt vãi chưởng.", "Thế thì ngả lưng nghỉ tí đi, cố quá quá cố đấy."),
    ("Alo", "Nghe đây bro ơi."),
    ("Test mic 1 2 3 4.", "Mic rõ, loa ấm, nói đi đại ca."),
    ("Ủa vậy hả?", "Chứ sao nữa ba."),
]


def generate_dataset(total_samples: int = 3500) -> None:
    """Generate diverse training set with target distribution."""
    samples = []
    
    # Target counts:
    # 35% user_food & habits
    # 15% user_exams
    # 20% environment
    # 10% knowledge
    # 5% self
    # 15% noise
    
    print(f"Generating {total_samples} samples...")

    while len(samples) < total_samples:
        time_str, _ = random.choice(TIMES)
        cat = random.choices(
            ["food_like", "food_dislike", "coding", "exam", "env_people", "knowledge", "self", "noise"],
            weights=[15, 10, 15, 12, 20, 10, 5, 13],
            k=1
        )[0]

        if cat == "food_like":
            food_item, feat, summ = random.choice(FOOD_LIKES)
            prefixes = [
                f"Nói m nghe, t nghiện món {food_item} dã man.",
                f"Hôm nay vừa đi ăn {food_item} về, đỉnh nóc kịch trần.",
                f"Thèm {food_item} quá m ơi, tối nay chắc phải đặt ăn.",
                f"Gu ăn uống của t là khoái nhất {food_item}.",
            ]
            user_msg = random.choice(prefixes)
            bot_reply = "Nghe thèm thế, quán đó nổi tiếng ngon mà."
            content_json = {
                "remember": True,
                "domain": "user",
                "features": [feat, "preference.likes"],
                "summary": summ
            }

        elif cat == "food_dislike":
            food_item, feat, summ = random.choice(FOOD_DISLIKES)
            prefixes = [
                f"T ghét cay ghét đắng cái trò {food_item}.",
                f"Nhắc m trước là t cực kỳ không thích {food_item} đâu đấy.",
                f"Nấu gì thì nấu chứ đừng bao giờ cho t {food_item}.",
                f"Dị ứng với {food_item} vcl, ăn vào là bực mình.",
            ]
            user_msg = random.choice(prefixes)
            bot_reply = "Nhớ rồi, né cái đó ra cho lành."
            content_json = {
                "remember": True,
                "domain": "user",
                "features": [feat, "preference.dislike"],
                "summary": summ
            }

        elif cat == "coding":
            habit_item, feat, summ = random.choice(CODING_HABITS)
            prefixes = [
                f"Tính t kỳ lạ thật, cứ phải {habit_item}.",
                f"Hôm nay lại ngồi {habit_item}, cuốn không dứt ra được.",
                f"Chia sẻ với m là t {habit_item}.",
                f"Đúng là coder, toàn {habit_item}.",
            ]
            user_msg = random.choice(prefixes)
            bot_reply = "Phong cách chuẩn dân công nghệ đấy, hiểu m luôn."
            content_json = {
                "remember": True,
                "domain": "user",
                "features": [feat, "habit.coding"],
                "summary": summ
            }

        elif cat == "exam":
            exam_item, feat, summ = random.choice(EXAM_EVENTS)
            prefixes = [
                f"Stress quá, {exam_item}.",
                f"Nhớ giùm t cái này: {exam_item}.",
                f"Đang bận sấp mặt vì {exam_item}.",
                f"Tuần này căng đét, {exam_item}.",
            ]
            user_msg = random.choice(prefixes)
            bot_reply = "Ghi nhận lịch trình rồi, cố lên bro!"
            content_json = {
                "remember": True,
                "domain": "user",
                "features": [feat, "schedule.academic"],
                "summary": summ
            }

        elif cat == "env_people":
            person_item, feat, summ = random.choice(PEOPLE_EVENTS)
            prefixes = [
                f"Ê có chuyện này, {person_item}.",
                f"Vừa gặp vụ này cười xỉu: {person_item}.",
                f"Nay đi học gặp {person_item}.",
                f"Kể m nghe, {person_item}.",
            ]
            user_msg = random.choice(prefixes)
            bot_reply = "Ủa vậy hả, nghe hấp dẫn đấy."
            content_json = {
                "remember": True,
                "domain": "environment",
                "features": [feat, "social.contact"],
                "summary": summ
            }

        elif cat == "knowledge":
            fact_item, feat, summ = random.choice(KNOWLEDGE_FACTS)
            prefixes = [
                f"Nay học được kiến thức này hay phết: {fact_item}.",
                f"Lưu lại tip code này nha: {fact_item}.",
                f"Đọc tài liệu thấy cái này đáng nhớ: {fact_item}.",
            ]
            user_msg = random.choice(prefixes)
            bot_reply = "Kiến thức hữu ích đấy, lưu vào sổ tay kỹ thuật rồi nhé."
            content_json = {
                "remember": True,
                "domain": "knowledge",
                "features": [feat, "knowledge.tech"],
                "summary": summ
            }

        elif cat == "self":
            fb_item, feat, summ = random.choice(SELF_FEEDBACK)
            prefixes = [
                f"Ê góp ý này, {fb_item}.",
                f"Từ nay về sau {fb_item} nhé bot.",
                f"Nhớ điều chỉnh lại nha: {fb_item}.",
            ]
            user_msg = random.choice(prefixes)
            bot_reply = "Đã rõ sếp, t tự update phong cách liền."
            content_json = {
                "remember": True,
                "domain": "self",
                "features": [feat, "persona.feedback"],
                "summary": summ
            }

        else: # noise / chitchat
            user_msg, bot_reply = random.choice(CHITCHAT_TURNS)
            content_json = {
                "remember": False
            }

        # Build full training dialogue in ChatML
        sample = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"[Time: {time_str}]\nUser: {user_msg}\nAssistant: {bot_reply}"},
                {"role": "assistant", "content": json.dumps(content_json, ensure_ascii=False)}
            ]
        }
        samples.append(sample)

    random.shuffle(samples)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"Successfully generated {len(samples)} training samples into: {OUTPUT_FILE}")


if __name__ == "__main__":
    generate_dataset(3600)
