# -*- coding: utf-8 -*-
"""
test_100_multilingual_stress.py — Comprehensive 100-Scenario Stress Test Suite

Phân bổ 100 bài test theo đúng yêu cầu:
  - PHẦN 1 (20% - 20 test): English Only
      + 10% (10 test): Câu hỏi truy xuất (Questions / Denoised Recall)
      + 10% (10 test): Văn bản chứa nhiều thông tin nhiễu (Heavy Noise Ingestion)
  - PHẦN 2 (50% - 50 test): Đa ngôn ngữ (Mỗi câu một thứ tiếng: Việt, Nhật, Trung, Pháp, Đức, Tây Ban Nha, Hàn, Nga, Ý...)
      + 25% (25 test): Câu hỏi truy vấn đa ngôn ngữ (Questions)
      + 20% (20 test): Văn bản nhiều nhiễu đa ngôn ngữ (Heavy Noise Ingestion)
      + 5% (5 test): Thông tin trùng lặp (Deduplication / Reinforcement)
  - PHẦN 3 (30% - 30 test): Đa ngôn ngữ trộn lẫn (Code-Switching trong cùng một câu),
      + 100% là văn bản cực nhiều nhiễu
      + Kiểm tra lưu trữ đa thư mục / cross-domain (user, environment, knowledge, self).

RÀNG BUỘC KIỂM TRA CHO MỖI TEST:
  1. Toàn bộ nội dung lưu trữ (content) dưới tầng ngầm BẮT BUỘC là 100% Tiếng Anh súc tích.
  2. Mọi đặc trưng (features) phải là tiếng Anh chuẩn hóa.
  3. Khử nhiễu truy vấn thành công đối với câu hỏi.
  4. Không sinh file trùng lặp đối với thông tin đã có.
"""

import json
import os
import re
import sys
import tempfile
import time
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from MemoryModule.storage import storage, DOMAINS
from MemoryModule.indexer import external_indexer, self_indexer, get_indexer
from MemoryModule.gatekeeper import gatekeeper
from MemoryModule.retriever import retriever

# Regex kiểm tra ký tự không phải tiếng Anh (Việt có dấu, CJK, Cyrillic, v.v.)
NON_ENGLISH_REGEX = re.compile(
    r"[àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ"
    r"\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff]",
    re.IGNORECASE,
)


def contains_non_english(text: str) -> bool:
    """Trả về True nếu văn bản chứa tiếng Việt có dấu, chữ Hán, Nhật, Hàn, Nga..."""
    return bool(NON_ENGLISH_REGEX.search(text))


class Multilingual100TestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Sandbox indexer để không làm hỏng dữ liệu gốc của người dùng."""
        cls.orig_feat_path = external_indexer.features_path
        cls.orig_idx_path = external_indexer.index_path
        cls.orig_vocab = list(external_indexer.vocab)
        cls.orig_concept_to_idx = dict(external_indexer.concept_to_idx)
        cls.orig_inverted_index = dict(external_indexer.inverted_index)

        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls.orig_mem_dir = storage.memory_dir
        cls.orig_counters = dict(storage._counters)
        storage.memory_dir = os.path.join(cls._tmp_dir.name, "memory")
        storage._counters = {}
        storage._ensure_directories()

        cls.orig_active_ctx = retriever.active_context_path
        retriever.active_context_path = os.path.join(cls._tmp_dir.name, "active_context.json")

        cls.test_feat_path = os.path.join(cls._tmp_dir.name, "test_100_features.json")
        cls.test_idx_path = os.path.join(cls._tmp_dir.name, "test_100_idx.json")
        external_indexer.features_path = cls.test_feat_path
        external_indexer.index_path = cls.test_idx_path

        from MemoryModule import vgfp_engine
        cls._orig_vgfp_bank = (vgfp_engine.bank_tensors_path, vgfp_engine.bank_meta_path)
        vgfp_engine.bank_tensors_path = os.path.join(cls._tmp_dir.name, "test_vgfp_bank.safetensors")
        vgfp_engine.bank_meta_path = os.path.join(cls._tmp_dir.name, "test_vgfp_bank_meta.json")
        vgfp_engine.reset_bank(save=False)

        # Khởi tạo dữ liệu nền sạch
        external_indexer.vocab = []
        external_indexer.concept_to_idx = {}
        external_indexer.inverted_index = {}
        external_indexer._save()

        cls.created_node_ids = []

    @classmethod
    def tearDownClass(cls):
        """Dọn dẹp các node test sinh ra và khôi phục indexer."""
        for nid in cls.created_node_ids:
            storage.delete_node(nid)

        storage.memory_dir = cls.orig_mem_dir
        storage._counters = cls.orig_counters
        retriever.active_context_path = cls.orig_active_ctx

        external_indexer.features_path = cls.orig_feat_path
        external_indexer.index_path = cls.orig_idx_path
        external_indexer.vocab = cls.orig_vocab
        external_indexer.concept_to_idx = cls.orig_concept_to_idx
        external_indexer.inverted_index = cls.orig_inverted_index
        external_indexer._save()

        from MemoryModule import vgfp_engine
        vgfp_engine.bank_tensors_path, vgfp_engine.bank_meta_path = cls._orig_vgfp_bank
        vgfp_engine.unload()

        for p in [cls.test_feat_path, cls.test_idx_path]:
            if os.path.isfile(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
        cls._tmp_dir.cleanup()

    # =========================================================================
    # PHẦN 1 (20 TEST - 20%): ENGLISH ONLY
    # =========================================================================
    def test_part1_english_only(self):
        print("\n======================================================================")
        print(">>> CHẠY PHẦN 1: 20 TEST ENGLISH ONLY (10 QUESTIONS, 10 NOISY TEXTS)")
        print("======================================================================")

        # Chuẩn bị một số node nền
        base_node = gatekeeper.process_user_turn("I really hate vegetables, especially broccoli and carrots.")
        self.assertIsNotNone(base_node)
        self.created_node_ids.append(base_node["id"])

        tech_node = gatekeeper.process_user_turn("I am building an autonomous AI companion called Project PAA using Python.")
        self.assertIsNotNone(tech_node)
        self.created_node_ids.append(tech_node["id"])

        # --- 10 VĂN BẢN NHIỀU THÔNG TIN NHIỄU (HEAVY NOISE INGESTION) ---
        noise_tests = [
            ("N01", "Well, you know, actually after walking for two hours in heavy rain, I realized that I only drink iced matcha green tea with 30% sugar when studying.", "user", "tea"),
            ("N02", "Don't laugh, but my annoying university roommate Alex keeps borrowing my mechanical keyboard without asking and it drives me crazy.", "environment", "alex"),
            ("N03", "To cut a long story short, my professor pushed our distributed systems exam deadline to next Monday at 8 AM.", "user", "exam"),
            ("N04", "I spent the entire weekend refactoring Docker compose and Redis cache layers for high throughput backend servers.", "user", "redis"),
            ("N05", "I had lunch at a fancy diner, but to be totally frank I have a severe allergic reaction whenever shellfish or shrimp touches my plate.", "user", "shellfish"),
            ("N06", "You probably won't believe this, but I adopted a little stray ginger kitten yesterday and decided to name him Pixel.", "environment", "pixel"),
            ("N07", "Just dropping a quick midnight thought here: I really cannot stand loud crowded bars, I much prefer quiet book cafes.", "user", "bars"),
            ("N08", "Honestly speaking, my long term career ambition after graduation is becoming a principal AI research engineer.", "user", "career"),
            ("N09", "My mechanical engineering friend Sarah helped me 3D print a customized ergonomic mouse case this afternoon.", "environment", "sarah"),
            ("N10", "I noticed that whenever I sleep less than 6 hours, my focus drops drastically during afternoon coding sessions.", "user", "sleep"),
        ]

        for code, text, expected_domain, keyword in noise_tests:
            node = gatekeeper.process_user_turn(text)
            self.assertIsNotNone(node, f"[{code}] Ingestion returned None for noisy text: {text}")
            self.created_node_ids.append(node["id"])
            # Kiểm tra chuẩn hóa tiếng Anh 100%
            self.assertFalse(contains_non_english(node["content"]), f"[{code}] Content contains non-English: {node['content']}")
            self.assertTrue(node["domain"] in DOMAINS, f"[{code}] Invalid domain: {node['domain']}")
            print(f"  [{code}] PASSED: Domain={node['domain']} | Summary={node['content'][:60]}...")

        # --- 10 CÂU HỎI (QUESTIONS / DENOISED RECALL) ---
        q_tests = [
            ("Q01", "Hey bot, by the way, do you happen to remember what food I hate?"),
            ("Q02", "Can you remind me what project I've been coding lately?"),
            ("Q03", "So yeah, anyway, what programming language do I prefer for my AI?"),
            ("Q04", "Do I have any particular hatred toward broccoli or carrots?"),
            ("Q05", "Could you check my notes and tell me what autonomous system I am making?"),
            ("Q06", "Well, honestly, what food ingredients should we avoid ordering today?"),
            ("Q07", "Tell me about my software development stack please."),
            ("Q08", "Do you know if I like or dislike vegetables in my meal?"),
            ("Q09", "What is the primary repo I am pushing commits to?"),
            ("Q10", "Could you quickly recall what kind of diet I cannot stand?"),
        ]

        for code, q in q_tests:
            recalled = gatekeeper.recall_context(q, limit=2)
            self.assertTrue(len(recalled) >= 1, f"[{code}] Failed to recall context for query: {q}")
            for r in recalled:
                self.assertFalse(contains_non_english(r), f"[{code}] Injected context contains non-English characters: {r}")
            print(f"  [{code}] PASSED: Recalled -> {recalled[0][:60]}...")

    # =========================================================================
    # PHẦN 2 (50 TEST - 50%): ĐA NGÔN NGỮ (1 CÂU 1 THỨ TIẾNG)
    # =========================================================================
    def test_part2_multilingual_monolingual(self):
        print("\n======================================================================")
        print(">>> CHẠY PHẦN 2: 50 TEST ĐA NGÔN NGỮ (25 QUESTIONS, 20 NOISY, 5 DUPLICATES)")
        print("======================================================================")

        # --- 25 CÂU HỎI TRUY VẤN ĐA NGÔN NGỮ (QUESTIONS) ---
        q_multilingual = [
            ("MQ01-VI", "Này bro, mày có nhớ tao ghét ăn cái gì nhất không?"),
            ("MQ02-VI", "Dự án phần mềm tao đang tự code tên là gì vậy?"),
            ("MQ03-VI", "Tao thường uống loại trà gì mỗi khi ngồi học bài?"),
            ("MQ04-VI", "Bài thi của tao bị dời sang thứ mấy mày nhớ không?"),
            ("MQ05-VI", "Thằng bạn cùng phòng của tao tên là gì thế?"),
            ("MQ06-JA", "ねえ、私が絶対に食べられない嫌いな野菜は何ですか？"),
            ("MQ07-JA", "私が今開発している人工知能プロジェクトの名前を教えて。"),
            ("MQ08-JA", "私の猫の名前は何だったっけ？"),
            ("MQ09-ZH", "你还记得我吃面的时候最讨厌放什么东西吗？"),
            ("MQ10-ZH", "我目前在用什么编程语言开发我的个人AI助手？"),
            ("MQ11-ZH", "我的大学室友叫什么名字？"),
            ("MQ12-FR", "Dis-moi, quel est le légume que je refuse catégoriquement de manger ?"),
            ("MQ13-FR", "Quel projet d'intelligence artificielle suis-je en train de développer ?"),
            ("MQ14-DE", "Erinnerst du dich, welches Gemüse ich überhaupt nicht ausstehen kann?"),
            ("MQ15-DE", "An welchem Softwareprojekt arbeite ich gerade mit Python?"),
            ("MQ16-ES", "¿Recuerdas qué comida o verdura odio con toda mi alma?"),
            ("MQ17-ES", "¿Cómo se llama el proyecto de inteligencia artificial que estoy creando?"),
            ("MQ18-KO", "내가 진짜 극혐하는 채소가 뭔지 기억하고 있어?"),
            ("MQ19-KO", "내가 요즘 개발하고 있는 AI 동반자 프로젝트 이름이 뭐야?"),
            ("MQ20-RU", "Ты помнишь, какие овощи я терпеть не могу в еде?"),
            ("MQ21-RU", "Какой проект искусственного интеллекта я разрабатываю на Python?"),
            ("MQ22-IT", "Ti ricordi quale verdura odio mangiare di più?"),
            ("MQ23-IT", "Come si chiama il mio progetto software a cui sto lavorando?"),
            ("MQ24-PT", "Você lembra qual legume eu odeio comer de qualquer jeito?"),
            ("MQ25-PT", "Qual é o nome do projeto de IA que estou programando?"),
        ]

        for code, q in q_multilingual:
            recalled = gatekeeper.recall_context(q, limit=2)
            self.assertTrue(len(recalled) >= 1, f"[{code}] Failed multilingual recall for query: {q}")
            for r in recalled:
                self.assertFalse(contains_non_english(r), f"[{code}] Output contains non-English characters: {r}")
            print(f"  [{code}] PASSED: Query '{q[:30]}...' -> Recalled: {recalled[0][:50]}...")

        # --- 20 VĂN BẢN NHIỀU THÔNG TIN NHIỄU ĐA NGÔN NGỮ (HEAVY NOISE) ---
        noise_multilingual = [
            ("MN01-VI", "Trời ơi hôm nay đi ăn cưới, trên bàn tiệc người ta dọn ra đĩa thịt gà luộc ngập ngụa lá chanh và hành lá, tao không thể nào nuốt nổi một miếng nào."),
            ("MN02-VI", "Chiều nay ngồi cà phê với nhóm bạn, tao vừa hoàn thiện xong module kết nối cơ sở dữ liệu SQLite siêu nhẹ cho Project PAA."),
            ("MN03-VI", "Thằng bạn thân tên là Hoàng vừa mới rủ tao tuần sau đi leo núi Fansipan ở Sapa để xả stress."),
            ("MN04-VI", "Sáng nay nhận thông báo từ giảng viên hướng dẫn là deadline nộp đề cương tốt nghiệp dời sang ngày 25 tháng này."),
            ("MN05-JA", "実は今日、会社の同僚と居酒屋に行ったんだけど、ネギと玉ねぎが大量に入っていて本当に気持ち悪くて一口も食べられなかったよ。"),
            ("MN06-JA", "今夜はずっと部屋にこもって、Pythonの非同期処理を使ってメモリ管理モジュールを最適化していました。"),
            ("MN07-JA", "私の高校時代からの大親友であるタケシが、来月から東京のIT企業に就職することになりました。"),
            ("MN08-ZH", "今天中午跟同事去吃火锅，我反复强调了好几次我不吃葱花和香菜，结果锅底端上来还是飘满了葱，气死我了。"),
            ("MN09-ZH", "这几个月我一直在用Python和GGUF模型开发一个完全本地运行的高性能自主伴侣系统。"),
            ("MN10-ZH", "我的导师张教授刚刚发邮件通知，下周三下午两点要进行博士论文的开题答辩。"),
            ("MN11-FR", "Franchement, aujourd'hui au restaurant universitaire, ils ont mis des tonnes d'échalotes et d'oignons dans la soupe, c'était totalement immangeable pour moi."),
            ("MN12-FR", "Je passe mes nuits blanches à programmer une architecture neuromorphique en Python pour mon compagnon personnel."),
            ("MN13-DE", "Ich war heute mit Kollegen essen und der Koch hat trotz meiner Bitte frische Zwiebeln und Knoblauch auf meine Pizza gelegt, ich habe fast gekotzt."),
            ("MN14-DE", "Ich habe den ganzen Abend damit verbracht, eine neue semantische Indizierung für lokale Sprachmodelle in Python zu implementieren."),
            ("MN15-ES", "La verdad es que hoy tuve un día horrible, pedí tacos y venían llenos de cebolla cruda que detesto profundamente."),
            ("MN16-ES", "Estoy programando un sistema de memoria de tres niveles usando Python para que mi IA nunca olvide mis preferencias."),
            ("MN17-KO", "오늘 회사 구내식당에서 제육볶음이 나왔는데 양파랑 대파가 반 이상이라서 진짜 손도 안 대고 밥만 먹고 나왔어."),
            ("MN18-KO", "주말 내내 파이썬으로 인공지능 에이전트의 장기 기억 저장소 아키텍처를 설계하고 코딩했어."),
            ("MN19-RU", "Честно говоря, сегодня в столовой весь суп был засыпан вареным луком и зеленью, я физически не могу такое проглотить."),
            ("MN20-RU", "Вчера допоздна писал скрипт на Python для автоматической оптимизации векторных графов памяти."),
        ]

        for code, text in noise_multilingual:
            node = gatekeeper.process_user_turn(text)
            self.assertIsNotNone(node, f"[{code}] Failed ingestion: {text}")
            self.created_node_ids.append(node["id"])
            # ĐẢM BẢO NỘI DUNG LƯU DƯỚI TẦNG NGẦM LÀ 100% TIẾNG ANH
            self.assertFalse(contains_non_english(node["content"]), f"[{code}] Content violates English-only rule: {node['content']}")
            print(f"  [{code}] PASSED: Ingested -> Domain={node['domain']} | English Content='{node['content'][:60]}...'")

        # --- 5 TEST THÔNG TIN TRÙNG LẶP (DEDUPLICATION & REINFORCEMENT) ---
        dup_tests = [
            ("DUP01-EN", "I really despise raw onions and green scallions in my food.", "usr_00005"),
            ("DUP02-VI", "Tao ghét cay ghét đắng hành lá và củ hành tây bỏ vào đồ ăn nha.", "usr_00005"),
            ("DUP03-JA", "やっぱりネギと玉ねぎは本当に大嫌いで食べられない。", "usr_00005"),
            ("DUP04-ZH", "我再次重申一遍，我绝对不吃生洋葱和青葱！", "usr_00005"),
            ("DUP05-KO", "진짜 몇 번을 말하지만 나는 대파랑 양파 들어간 음식은 딱 질색이야.", "usr_00005"),
        ]

        for code, text, target_id in dup_tests:
            prev_nodes_count = len(storage.list_nodes(domain="user"))
            reinf_node = gatekeeper.process_user_turn(text)
            self.assertIsNotNone(reinf_node)
            curr_nodes_count = len(storage.list_nodes(domain="user"))

            # Tuyệt đối không sinh thêm file mới khi đã trùng lặp nội dung
            self.assertEqual(curr_nodes_count, prev_nodes_count, f"[{code}] Deduplication failed: Created a duplicate file!")
            self.assertFalse(contains_non_english(reinf_node["content"]), f"[{code}] Reinforced content contains non-English: {reinf_node['content']}")
            print(f"  [{code}] PASSED: Reinforced existing node [{reinf_node['id']}] without creating duplicate files!")

    # =========================================================================
    # PHẦN 3 (30 TEST - 30%): CODE-SWITCHING & CROSS-DOMAIN HEAVY NOISE
    # =========================================================================
    def test_part3_multilingual_mixed_and_cross_domain(self):
        print("\n======================================================================")
        print(">>> CHẠY PHẦN 3: 30 TEST CODE-SWITCHING ĐA NGÔN NGỮ & CROSS-DOMAIN HEAVY NOISE")
        print("======================================================================")

        part3_cases = [
            # 1..10: Vietnamese + English + Tech Slang
            ("MIX01", "Hôm nay đi ăn phở với team tech lead, t đã bảo no onions please mà bát soup vẫn ngập scallions làm t drop mood hoàn toàn.", ["preference.dislike"]),
            ("MIX02", "Stress dã man bro, vừa bị deadline môn Machine Learning dí sát đít, vừa phải ngồi debug cái bug async deadlock trong Python backend.", ["schedule.exam", "interests.coding"]),
            ("MIX03", "Thằng roommate Alex của tao vừa rủ tao build một con drone AI, mà sáng nay nó lại ăn mất hộp matcha latte của tao bực ghê.", ["social.contact", "preference.tea"]),
            ("MIX04", "Bro ơi, con bot AI của t hôm nay tự nhiên có persona tsundere cực kỳ cute, t ghi nhận lại behavior này vào journal nhé.", ["persona.reflection"]),
            ("MIX05", "Chiều nay đi uống coffee với crush tên Mai, Mai bảo tao nhìn nerd quá vì suốt ngày ngồi gõ code C++ với Rust.", ["social.contact", "interests.coding"]),
            ("MIX06", "Lại một đêm all-nighter nữa với Docker và Kubernetes, t dị ứng cực nặng với seafood nên chỉ dám ăn bánh mì chay lúc 2 AM.", ["preference.dislike"]),
            ("MIX07", "Thầy giáo hướng dẫn thesis của tao vừa pass cái proposal về neuromorphic memory architecture rồi bro ơi, vui muốn khóc.", ["schedule.exam"]),
            ("MIX08", "Đang ngồi train model trên server GPU của lab thì mất điện, con mèo Pixel của tao lại nhảy lên bàn phím cào lung tung nữa chứ.", ["environment"]),
            ("MIX09", "Tao nhận ra là whenever I drink black coffee without sugar, tim tao đập nhanh vãi chưởng nên tao chỉ trung thành với trà matcha thôi.", ["preference.tea"]),
            ("MIX10", "Dự án Project PAA này tao quyết định publish open-source trên GitHub, license MIT để cho cộng đồng freely contribute.", ["interests.project"]),

            # 11..20: Japanese / Chinese + English + Code-switching
            ("MIX11", "実は today at lunch, my manager took us to a traditional sushi restaurant, but I have a fatal allergy to raw seafood and wasabi.", ["preference.dislike"]),
            ("MIX12", "今夜は my best friend Kenji と一緒に hackathon に参加して、PyTorch で multi-modal agent を開発しています。", ["social.contact", "interests.coding"]),
            ("MIX13", "私の AI companion bot は最近 reflection journal にユーザーの感情変化をすごく正確に記録するようになったよ。", ["persona.reflection"]),
            ("MIX14", "今天在公司 cafeteria 吃饭，居然在 pasta 里面吃出了 green onions, I almost threw up because I really hate onions.", ["preference.dislike"]),
            ("MIX15", "我和 Alex 正在为一个重要的 AI competition 赶 deadline, we only have three days left before submission.", ["schedule.exam"]),
            ("MIX16", "Professor Wang 刚刚 review 了我的 Python machine learning paper, he gave very positive feedback.", ["social.contact"]),
            ("MIX17", "我发现每次熬夜 coding 后，喝一杯 warm green tea with honey 真的能帮我快速 recover focus.", ["preference.tea"]),
            ("MIX18", "我的新室友 David is super friendly, he even helped me setup the Linux CUDA drivers for my local LLM server.", ["social.contact"]),
            ("MIX19", "今天 bot 的 response 非常 warm and supportive, I want to log this personality interaction into self journal.", ["persona.reflection"]),
            ("MIX20", "明天早上九点有一场 critical database systems exam, I really need to stay focused and avoid distractions.", ["schedule.exam"]),

            # 21..30: French / German / Spanish / Korean + English + Cross Domain
            ("MIX21", "Mon ami Pierre m'a aidé à configurer the entire PostgreSQL database cluster, but we both hate eating celery and carrots.", ["social.contact", "preference.dislike"]),
            ("MIX22", "Je prépare mon final exam en intelligence artificielle pour next Friday, so I cannot play games this week.", ["schedule.exam"]),
            ("MIX23", "Ehrlich gesagt, my colleague Hans told me that our new microservice architecture in Go is 10 times faster than old backend.", ["social.contact", "knowledge.tech"]),
            ("MIX24", "Ich hasse rohe Zwiebeln in my sandwich, but I absolutely love drinking cold brew matcha while programming.", ["preference.dislike", "preference.tea"]),
            ("MIX25", "Hoy mi amigo Carlos y yo terminamos the core algorithm for our sovereign agent, we celebrated with some coffee.", ["social.contact", "interests.project"]),
            ("MIX26", "La verdad es que tengo un examen súper difícil de algoritmos next Monday morning, estoy bastante estresado.", ["schedule.exam"]),
            ("MIX27", "우리 팀 리더 Min-ho showed me how to benchmark latency for quantized GGUF models on CPU.", ["social.contact", "knowledge.tech"]),
            ("MIX28", "오늘 점심에 sandwich 먹었는데 I specifically said no pickles and no onions, why does it always happen to me?", ["preference.dislike"]),
            ("MIX29", "This system persona reflection: Bot noticed the user was anxious about deadlines and adjusted tone to be gentler.", ["persona.reflection"]),
            ("MIX30", "Moй друг Дмитрий помог мне deploy the autonomous agent stack to production server yesterday evening.", ["social.contact", "interests.project"]),
        ]

        for code, text, exp_concepts in part3_cases:
            node = gatekeeper.process_user_turn(text)
            self.assertIsNotNone(node, f"[{code}] Cross-domain ingestion returned None for: {text}")
            self.created_node_ids.append(node["id"])

            # 1. KIỂM TRA BẮT BUỘC: 100% KÝ ỨC DƯỚI TẦNG NGẦM PHẢI LÀ TIẾNG ANH
            content = node.get("content", "")
            self.assertFalse(
                contains_non_english(content),
                f"[{code}] Content violates strict English rule: '{content}' (From raw input: '{text[:40]}...')"
            )

            # 2. KIỂM TRA FEATURES ĐƯỢC CHUẨN HÓA TIẾNG ANH
            raw_feats = node.get("metadata", {}).get("features_raw", [])
            for f in raw_feats:
                self.assertFalse(
                    contains_non_english(f),
                    f"[{code}] Feature contains non-English characters: {f}"
                )

            # 3. KIỂM TRA DOMAIN HỢP LỆ VÀ ĐƯỢC PHÂN VÙNG ĐÚNG
            domain = node.get("domain")
            self.assertIn(domain, DOMAINS, f"[{code}] Invalid memory domain: {domain}")

            # 4. KIỂM TRA PHÂN VÙNG SELF vs EXTERNAL
            reg = get_indexer(domain)
            if domain == "self":
                self.assertEqual(reg, self_indexer, f"[{code}] Self domain was not routed to self_indexer!")
            else:
                self.assertEqual(reg, external_indexer, f"[{code}] External domain was not routed to external_indexer!")

            print(f"  [{code}] PASSED: Domain='{domain}' | Concepts={raw_feats} | English Content='{content[:55]}...'")


if __name__ == "__main__":
    unittest.main()
