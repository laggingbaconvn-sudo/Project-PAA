# PROJECT MASTER TRACKER: ARCHITECTURE, STATUS & 3-STREAM ROADMAP
> **Project**: ProjectPAA (Neuromorphic Autonomous AI Assistant)  
> **Updated**: 30-11-2026 | **Strategy**: 3 Parallel Streams (Web UI, SLM 97.5M, Main Project)

---

## 🧭 TỔNG QUAN CHIẾN LƯỢC 3 LUỒNG SONG SONG

```mermaid
flowchart TD
    subgraph Stream1["Luồng 1: Web UI & UX"]
        W1["index_fixing_one.html"] --> W2["Settings Modal (Identity, Voice, Models)"]
        W2 --> W3["Memory Vault Visualizer (Chưa làm)"]
        W3 --> W4["Deploy to tier4_storage/web/index.html"]
    end

    subgraph Stream2["Luồng 2: SLM 97.5M CPU Gatekeeper"]
        S1["Đặc tả Kiến trúc 97.5M Params"] --> S2["Dataset Triples & Entity Extraction"]
        S2 --> S3["Training / Fine-tuning & GGUF Quant"]
        S3 --> S4["Tích hợp CPU Inference vào Memory Gatekeeper"]
    end

    subgraph Stream3["Luồng 3: Main Project Core"]
        M1["4-Tier Neuromorphic Architecture (Cleaned)"] --> M2["ms_prompt.md (Name_, User, Date_, REFLECT)"]
        M2 --> M3["Chuyển JSON wrapper sang Raw Tag Streaming"]
        M3 --> M4["E2E Autonomous Loop [/NEXT/] & Tool Calling"]
    end

    W1 -.->|POST /api/profile| M1
    M2 -.->|Feed [REFLECT] facts| S4
    M1 -.->|4-Vault Recall & Decay| W3
```

---

## 🌐 LUỒNG 1: THIẾT KẾ GIAO DIỆN WEB (WEB UI & UX)

File hiện hành: [`web/index_fixing_one.html`](file:///C:/AIProject/ProjectPPA/web/index_fixing_one.html)  
File đích triển khai: [`tier4_storage/web/index.html`](file:///C:/AIProject/ProjectPPA/tier4_storage/web/index.html)

### ✅ Những gì ĐÃ LÀM:
1. **Xoá sổ hoàn toàn Emotion UI**: Gỡ bỏ 8 thanh trượt cảm xúc (sliders), các nhãn trạng thái cảm xúc và khối preview cảm xúc cũ.
2. **Loại bỏ Header thừa**: Bỏ thanh `<header>` chứa `New Chat` trùng lặp và icon loa cũ; thay bằng nút mở sidebar nổi `#sidetoggle` ở góc trên trái và huy hiệu `Private · memory off` ở góc trên phải.
3. **Định danh động (Dynamic Identity)**:
   - Các vị trí: Tiêu đề sidebar (`#brand-name`), nhãn AI chat (`.ai .who`), placeholder ô nhập (`Message Assistant...`), và `<title>` trang web đều đồng bộ với biến `{{Name_}}` (mặc định: `Assistant`).
4. **Settings Modal trung tâm (`#settings-modal`)**:
   - Căn giữa màn hình, viền bo tròn 14px, chia 5 tab chuyên biệt:
     - **Identity**: Cấu hình `AI Name` (`{{Name_}}`) và `Your Name` (`{{User}}`), kết nối API `POST /api/profile` và nút Reset Default.
     - **Models & Keys**: Điều chỉnh Context Window (14–22 messages), chọn Model (Local/Cloud), quản lý API Keys (Gemini, OpenRouter, Groq...).
     - **Personality**: Quản lý Persona card (chọn, tạo mới, chỉnh sửa mô tả, xóa).
     - **Voice**: Công tắc tự động đọc (Auto-speak), chọn giọng đọc Piper/Edge-TTS, nút Test Voice.
     - **System**: Hiển thị đồng hồ đồng bộ Trusted Clock (`/api/time`) và nút Tắt Server an toàn.

### ⏳ Những gì CHƯA LÀM (Roadmap tiếp theo):
- [ ] **Memory Page / Visualizer**: Xây dựng trang hoặc modal trực quan hóa 4 kho ký ức (`User`, `Knowledge`, `Environment`, `Self`), hiển thị node ký ức, mức độ suy giảm Ebbinghaus, tìm kiếm fact và nút xóa/quên ký ức.
- [ ] **Hiển thị khối suy nghĩ `[REFLECT]`**: Render khối `[REFLECT]` thành thẻ accordion gấp gọn (`<details>`), có hiệu ứng "Thinking / Reasoning trace" mượt mà để không làm rối bong bóng chat của user.
- [ ] **Đồng bộ bản hoàn thiện**: Copy đè `web/index_fixing_one.html` vào `tier4_storage/web/index.html` khi duyệt xong giao diện.
- [ ] **Tối ưu Mobile / Responsive**: Kiểm tra lại drawer sidebar và popup settings trên màn hình điện thoại/tablet nhỏ.

---

## 🧠 LUỒNG 2: KIẾN TRÚC SLM 97.5M PARAMS (CPU GATEKEEPER)

Mục tiêu: Mô hình ngôn ngữ nhỏ chạy thuần trên **CPU** với độ trễ < 15ms, đảm nhiệm vai trò **Front-Door Ingestion & Feature Extractor** cho bộ nhớ neuromorphic mà không phụ thuộc vào GPU hay LLM chính.

### ✅ Những gì ĐÃ LÀM:
1. **Lược bỏ gánh nặng Emotion**: Xóa bỏ hoàn toàn nhiệm vụ tính toán vector cảm xúc 8 trục và ma trận 16-bit phức tạp ở V1; tập trung tài nguyên 97.5M params 100% cho bóc tách tri thức và liên kết đồ thị.
2. **Quy chuẩn hóa đầu vào qua `[REFLECT]`**:
   - Đã xác lập chuẩn format tóm tắt trong `ms_prompt.md`:
     - Bắt buộc dùng tiếng Anh chuẩn hóa.
     - Triệt tiêu đại từ nhân xưng gián tiếp (*no he/she/they/it*).
     - Chuẩn hóa mốc thời gian dạng `DD-MM-YYYY`.
     - Xuất dạng gạch đầu dòng ngắn gọn (mỗi fact 1 dòng độc lập).
3. **Cơ chế bất đồng bộ nền (Zero Chat Latency)**: Cổng `memory_process_frontdoor()` trong `server_orchestrator.py` đã sẵn sàng nhận text chạy nền qua ThreadPool.

### ⏳ Những gì CHƯA LÀM (Roadmap tiếp theo):
- [ ] **Đặc tả Kiến trúc Mô hình (Model Specs)**:
  - Chọn backbone phù hợp cho ~97.5M parameters (ví dụ: biến thể dựa trên kiến trúc LLaMA/Qwen/SmolLM với 12-16 layers, hidden_dim 512-768, GQA 4 heads).
  - Định dạng lượng tử hóa: GGUF (`Q4_K_M` hoặc `Q8_0`) để chạy trực tiếp qua `llama-cpp-python` trên CPU x86/ARM.
- [ ] **3 Nhiệm vụ cốt lõi của SLM 97.5M**:
  1. *Classification & Vault Routing*: Phân loại fact vào 1 trong 4 kho (`user`, `knowledge`, `environment`, `self`).
  2. *Triple Extraction*: Trích xuất cấu trúc bộ ba `(Subject, Predicate, Object)` để tạo Edge trong Knowledge Graph.
  3. *Importance & Stability Scoring*: Dự đoán trọng số ghi nhớ ban đầu $S_0$ cho thuật toán suy giảm Ebbinghaus.
- [ ] **Tạo Dataset & Huấn luyện (Synthetic Pipeline)**:
  - Viết script sinh dataset synthetic từ các đoạn `[REFLECT]` mẫu $\rightarrow$ nhãn Vault, Triple, và Score.
  - Kịch bản Fine-tuning / LoRA cho mô hình 97.5M.
- [ ] **Đấu nối Runtime vào Backend**:
  - Tích hợp model vào [`tier2_domain_logic/memory/gatekeeper.py`](file:///C:/AIProject/ProjectPPA/tier2_domain_logic/memory/gatekeeper.py).

---

## ⚡ LUỒNG 3: MAIN PROJECT CORE & ORCHESTRATOR

Mục tiêu: Động cơ chính điều phối toàn bộ hệ thống (4-Tier Architecture, Prompt Engineering, Memory Vaults, Autonomous Execution, Routing).

### ✅ Những gì ĐÃ LÀM:
1. **Kiến trúc 4-Tier Neuromorphic chuẩn hóa**:
   - Tier 1: Orchestrators (`server_orchestrator.py`).
   - Tier 2: Domain Logic (`chat/`, `memory/`, `linking/`, `engines/`).
   - Tier 3: Libraries (`text_utils.py`, `trusted_clock.py`).
   - Tier 4: Storage (`prompts/`, `data/`, `chats/`, `memory/`, `web/`, `personalities/`).
   - Đã vượt qua toàn bộ 11 test suites (284+ unit/integration tests).
2. **Xoá sạch hoàn toàn Emotion Engine**: Loại bỏ sạch sẽ `emotion_engine.py`, `core/emotionfunc.py`, state JSON và các hàm liên kết cảm xúc trong `link_taker.py`.
3. **Bộ nhớ 4-Vault & Suy giảm Ebbinghaus**: Hoạt động ổn định với cơ chế tự động củng cố khi được truy xuất (Reconsolidation) và dọn dẹp node mờ nhạt (Decay prune).
4. **Hệ thống Tool Tự Trị (Autonomous Tool Calling)**:
   - Web Search & Knowledge Ingestion: `[SEARCH: query="...", range="once"|"all"]`.
   - Memory Recall: `[RECALL: query="...", vault="..."]`.
   - Inline Slash Protocol: `/time ;`, `/time clockset <duration> ;`.
   - Vòng lặp tự trị đa lượt: Thẻ `[/NEXT/]["goal"]`.
5. **Động cơ Định danh & Template Variables**:
   - Lưu trữ `profile.json` (mặc định: `Assistant` & `User`).
   - Tự động thay thế biến: `{{Name_}}`, `{{User}}`, `{{Date_}}` (DD-MM-YYYY) vào System Prompt mỗi turn chat.
6. **Ưu tiên System Prompt `.md`**:
   - `server_orchestrator.py` tự động phát hiện và ưu tiên nạp file [`ms_prompt.md`](file:///C:/AIProject/ProjectPPA/ms_prompt.md) trước `.txt`.

### ⏳ Những gì CHƯA LÀM (Roadmap tiếp theo):
- [ ] **Hoàn thiện phần `# TOOLS` trong `ms_prompt.md`**: Viết nốt phần hướng dẫn cú pháp các tool và quy tắc gọi tool từ dòng 49.
- [ ] **Chuyển từ JSON Wrapper sang Raw Tag Streaming**:
   - Hiện tại hệ thống vẫn đang ép model trả về `{"user_response": "..."}` qua JSON Schema.
   - Cần chuyển hẳn sang output Markdown trực tiếp kèm thẻ `[REFLECT]` và `[/NEXT/]`.
   - Giúp giảm độ trễ Time-to-First-Token (TTFT), loại bỏ hoàn toàn lỗi escape ký tự `\` hay quote trong JSON.
- [ ] **Cập nhật `ReplyStreamExtractor` cho `[REFLECT]`**:
   - Bóc tách phần `[REFLECT]...[/REFLECT]` trong lúc model đang stream:
     - Đẩy nội dung reflect sang luồng nền cho SLM bóc tách ký ức.
     - Phát event SSE `thinking_step` lên Web UI.
     - Chỉ stream phần câu trả lời sạch đến bong bóng chat của user.
- [ ] **E2E Integration Test**: Chạy kiểm thử toàn trình từ Web UI $\rightarrow$ Chat với LLM $\rightarrow$ Gọi tool tự trị $\rightarrow$ Lưu ký ức $\rightarrow$ Trả kết quả.

---

## 📁 DANH MỤC FILE TRỌNG YẾU ĐỂ THEO DÕI

| Luồng | Đường dẫn File | Vai trò |
| :--- | :--- | :--- |
| **Stream 1 (Web)** | [`web/index_fixing_one.html`](file:///C:/AIProject/ProjectPPA/web/index_fixing_one.html) | Giao diện mới đang hoàn thiện (Settings, Identity, Voice). |
| | [`tier4_storage/web/index.html`](file:///C:/AIProject/ProjectPPA/tier4_storage/web/index.html) | File giao diện chính server phục vụ cho client. |
| **Stream 2 (SLM)** | [`tier2_domain_logic/memory/gatekeeper.py`](file:///C:/AIProject/ProjectPPA/tier2_domain_logic/memory/gatekeeper.py) | Cổng nạp ký ức, nơi SLM 97.5M sẽ cắm vào để trích xuất fact. |
| | [`tier2_domain_logic/linking/link_taker.py`](file:///C:/AIProject/ProjectPPA/tier2_domain_logic/linking/link_taker.py) | Động cơ liên kết cạnh và đồ thị ký ức tương quan. |
| **Stream 3 (Core)**| [`ms_prompt.md`](file:///C:/AIProject/ProjectPPA/ms_prompt.md) | File System Prompt chính thức của LLM. |
| | [`tier1_orchestrators/server_orchestrator.py`](file:///C:/AIProject/ProjectPPA/tier1_orchestrators/server_orchestrator.py) | Máy chủ trung tâm điều phối chat, stream, tool và API. |
| | [`tier4_storage/data/profile.json`](file:///C:/AIProject/ProjectPPA/tier4_storage/data/profile.json) | File lưu cấu hình tên AI (`Name_`) và User (`User`). |
| | [`tier4_storage/prompts/chat/slash_protocol.txt`](file:///C:/AIProject/ProjectPPA/tier4_storage/prompts/chat/slash_protocol.txt) | Quy chuẩn cú pháp Slash command inline. |
