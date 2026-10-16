# -*- coding: utf-8 -*-
"""
memory_normalizer.py — bước chuẩn hóa thời gian DETERMINISTIC cho memory.

Vị trí trong pipeline (tiền thân của Memory Management):

    Memory Selector (model — có thể ghi "hôm nay", "thứ hai tuần sau")
        ↓
    memory_normalizer  ← BƯỚC NÀY: đổi cụm tương đối → ngày tuyệt đối bằng CODE
        ↓
    Output Router → memory_selector_input.txt

Nguyên tắc:
    - CHỈ thay những cụm thời gian tương đối RÕ RÀNG mà model ghi.
    - KHÔNG BAO GIỜ bịa thêm ngày nếu câu không có cụm thời gian nào
      (câu không đổi → trả nguyên văn).
    - Hoàn toàn deterministic: cùng input + cùng today → cùng output.
    - Đây là xử lý của framework (trước Router), không vi phạm hợp đồng
      "Router không được sửa payload" — Router vẫn nhận text đã chuẩn hóa
      và ghi nguyên văn.

Cụm được hỗ trợ (tiếng Việt):
    hôm nay / tối nay / sáng nay / chiều nay / đêm nay  → ngày hiện tại
    hôm qua                                             → hôm nay - 1
    ngày mai / mai                                      → hôm nay + 1
    N ngày nữa / N ngày trước                           → hôm nay ± N
    N tuần nữa / N tuần trước                           → hôm nay ± 7N
    N tháng nữa / N tháng trước                         → hôm nay ± N tháng (clamp cuối tháng)
    thứ hai…chủ nhật + "tuần sau"                       → ngày thứ đó của tuần kế tiếp
    tuần sau                                            → "tuần sau (bắt đầu YYYY-MM-DD)"
    tháng sau / tháng trước                             → "tháng sau (YYYY-MM)"

Cụm được hỗ trợ (English — model hay ghi fact tiếng Anh):
    today / yesterday / tomorrow                        → ngày tuyệt đối
    tonight / this morning / this afternoon / evening   → "cụm (YYYY-MM-DD)"
    next Monday…Sunday                                  → ngày thứ đó của tuần kế tiếp
    in N days/weeks/months · N days/weeks/months ago    → ngày tuyệt đối
    next week / next month                              → "cụm (ngày/tháng neo)"
"""

from __future__ import annotations

import re
from calendar import monthrange
from datetime import date, timedelta

# thứ trong tuần: tên tiếng Việt → số thứ tự ISO (0 = thứ Hai)
_WEEKDAYS = {
    "hai": 0, "ba": 1, "tư": 2, "năm": 3, "sáu": 4, "bảy": 5, "chủ nhật": 6,
}

# các cụm "phần ngày" + chỉ thị cách ghép ngày tuyệt đối
_PART_OF_DAY = {
    "hôm nay": "{d}",
    "tối nay": "tối {d}",
    "sáng nay": "sáng {d}",
    "chiều nay": "chiều {d}",
    "đêm nay": "đêm {d}",
    "hôm qua": "{d1}",
    "ngày mai": "{d2}",
    "mai": "{d2}",
}

_VI_MONTH = ["", "tháng 1", "tháng 2", "tháng 3", "tháng 4", "tháng 5", "tháng 6",
             "tháng 7", "tháng 8", "tháng 9", "tháng 10", "tháng 11", "tháng 12"]


def _fmt(d: date) -> str:
    return d.strftime("%Y-%m-%d")


def _next_weekday(today: date, weekday: int) -> date:
    """Ngày thứ X của TUẦN KẾ TIẾP (X = số thứ tự ISO: 0 = thứ Hai)."""
    next_monday = today + timedelta(days=(0 - today.weekday()) % 7 or 7)
    return next_monday + timedelta(days=weekday)


def _add_months(today: date, months: int) -> date:
    month_index = today.month - 1 + months
    year = today.year + month_index // 12
    month = month_index % 12 + 1
    day = min(today.day, monthrange(year, month)[1])
    return date(year, month, day)


def _build_rules() -> list[tuple[re.Pattern, object]]:
    """Danh sách (regex, hàm thay thế) — cài LONGEST-MATCH trước."""
    rules: list[tuple[re.Pattern, object]] = []

    # "thứ {X} tuần sau" + "chủ nhật tuần sau" (CN không có "thứ" đứng trước)
    # — phải cài TRƯỚC luật "tuần sau" đơn để không bị cướp match
    def weekday_next(m: re.Match, today: date) -> str:
        name = m.group(1).lower() if m.re.groups else "chủ nhật"
        return _fmt(_next_weekday(today, _WEEKDAYS[name]))

    rules.append((re.compile(r"thứ\s+(hai|ba|tư|năm|sáu|bảy)\s+tuần\s+sau",
                             re.IGNORECASE), weekday_next))
    rules.append((re.compile(r"chủ\s+nhật\s+tuần\s+sau", re.IGNORECASE), weekday_next))

    # "N tháng nữa/trước"
    def months_rel(m: re.Match, today: date) -> str:
        n = int(m.group(1))
        d = _add_months(today, n if m.group(2).lower() == "nữa" else -n)
        return _fmt(d)

    rules.append((re.compile(r"(\d{1,2})\s+tháng\s+(nữa|trước)", re.IGNORECASE), months_rel))

    # "N tuần nữa/trước"
    def weeks_rel(m: re.Match, today: date) -> str:
        n = int(m.group(1))
        d = today + timedelta(weeks=n if m.group(2).lower() == "nữa" else -n)
        return _fmt(d)

    rules.append((re.compile(r"(\d{1,2})\s+tuần\s+(nữa|trước)", re.IGNORECASE), weeks_rel))

    # "N ngày nữa/trước"
    def days_rel(m: re.Match, today: date) -> str:
        n = int(m.group(1))
        d = today + timedelta(days=n if m.group(2).lower() == "nữa" else -n)
        return _fmt(d)

    rules.append((re.compile(r"(\d{1,3})\s+ngày\s+(nữa|trước)", re.IGNORECASE), days_rel))

    # "hôm qua", "ngày mai", "hôm nay", "tối nay"… (cụm dài trước từ "mai" đơn).
    # \b bắt buộc: không có nó thì "mai" trong "email"/"gmail" cũng bị đổi thành
    # ngày ("gửi email" → "gửi em2026-09-27l" =)))
    for phrase, template in _PART_OF_DAY.items():
        def make(template=template):
            def repl(m: re.Match, today: date) -> str:
                out = template.format(d=_fmt(today), d1=_fmt(today - timedelta(days=1)),
                                      d2=_fmt(today + timedelta(days=1)))
                # giữ nguyên chữ hoa đầu câu: "Tối nay" → "Tối 2026-09-26"
                if m.group(0)[:1].isupper() and out[:1].islower():
                    out = out[:1].upper() + out[1:]
                return out
            return repl
        rules.append((re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE), make()))

    # ---------------------------------------------------------------- English
    # Model thường ghi fact tiếng Anh ("scheduled a session today",
    # "(finished yesterday)") — không chuẩn hóa thì relative date treo vĩnh viễn
    # trong store. Cùng triết lý: chỉ đổi cụm RÕ RÀNG, không bịa ngày.
    _WEEKDAYS_EN = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
                    "friday": 4, "saturday": 5, "sunday": 6}

    def weekday_next_en(m: re.Match, today: date) -> str:
        return _fmt(_next_weekday(today, _WEEKDAYS_EN[m.group(1).lower()]))

    rules.append((re.compile(r"\bnext\s+(monday|tuesday|wednesday|thursday|"
                             r"friday|saturday|sunday)\b", re.IGNORECASE),
                  weekday_next_en))

    def rel_en(m: re.Match, today: date) -> str:
        # 2 nhánh: "in N unit" (g1=N, g2=unit) | "N unit ago" (g3=N, g4=unit)
        n = int(m.group(1) or m.group(3))
        unit = (m.group(2) or m.group(4)).lower().rstrip("s")
        if unit == "month":
            d = _add_months(today, n)
        else:
            delta = timedelta(days=n) if unit == "day" else timedelta(weeks=n)
            d = today + delta if m.group(1) else today - delta
        return _fmt(d)

    rules.append((re.compile(r"\b(?:in\s+(\d+)\s+(days?|weeks?|months?)|"
                             r"(\d+)\s+(days?|weeks?|months?)\s+ago)\b",
                             re.IGNORECASE), rel_en))

    for phrase in ("today", "yesterday", "tomorrow", "tonight",
                   "this morning", "this afternoon", "this evening"):
        def make_en(phrase=phrase):
            def repl(m: re.Match, today: date) -> str:
                if phrase == "today":
                    return _fmt(today)
                if phrase == "yesterday":
                    return _fmt(today - timedelta(days=1))
                if phrase == "tomorrow":
                    return _fmt(today + timedelta(days=1))
                # tonight / this morning… — giữ cụm, neo ngày: mất mốc "buổi"
                # thì câu mất nghĩa (style giống "tuần sau (bắt đầu …)")
                return "%s (%s)" % (m.group(0), _fmt(today))
            return repl
        rules.append((re.compile(r"\b" + re.escape(phrase) + r"\b",
                                 re.IGNORECASE), make_en()))

    def week_next_en(m: re.Match, today: date) -> str:
        monday = today + timedelta(days=(0 - today.weekday()) % 7 or 7)
        return "next week (starting %s)" % _fmt(monday)

    rules.append((re.compile(r"\bnext\s+week\b", re.IGNORECASE), week_next_en))

    _MONTHS_EN = ["", "January", "February", "March", "April", "May", "June",
                  "July", "August", "September", "October", "November",
                  "December"]

    def month_next_en(m: re.Match, today: date) -> str:
        d = _add_months(today, 1)
        return "next month (%s %d)" % (_MONTHS_EN[d.month], d.year)

    rules.append((re.compile(r"\bnext\s+month\b", re.IGNORECASE), month_next_en))

    # ---------------------------------------------------------- format ngày
    # Ngày đã absolute nhưng ghi dạng chữ ("October 2, 2026", "2 October 2026",
    # "ngày 2 tháng 10 năm 2026") → ISO YYYY-MM-DD. Nếu không chuẩn hóa thì
    # cùng một fact ghi 2 kiểu sẽ qua lưới near-duplicate (token "October" ≠
    # "10") — đã xác nhận 27/09: "launch date: October 2, 2026" lọt qua dù
    # store có "…scheduled for 2026-10-02".
    _MONTH_PREFIX = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5,
                     "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10,
                     "nov": 11, "dec": 12}
    _ORD = r"(?:st|nd|rd|th)?"

    def _iso_or_same(m: re.Match, month: int, day: int, year: int) -> str:
        try:
            return _fmt(date(year, month, day))
        except ValueError:
            return m.group(0)   # ngày không tồn tại (31/02…) → giữ nguyên văn

    def date_us(m: re.Match, today: date) -> str:
        return _iso_or_same(m, _MONTH_PREFIX[m.group(1).lower()[:3]],
                            int(m.group(2)), int(m.group(3)))

    def date_uk(m: re.Match, today: date) -> str:
        return _iso_or_same(m, _MONTH_PREFIX[m.group(2).lower()[:3]],
                            int(m.group(1)), int(m.group(3)))

    def date_vi(m: re.Match, today: date) -> str:
        return _iso_or_same(m, int(m.group(2)), int(m.group(1)),
                            int(m.group(3)))

    _MON = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
            r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
            r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
    # October 2, 2026 / Oct 2nd 2026
    rules.append((re.compile(r"\b" + _MON + r"\.?\s+(\d{1,2})" + _ORD +
                             r"\s*,?\s+(\d{4})\b", re.IGNORECASE), date_us))
    # 2 October 2026 / 2nd Oct, 2026
    rules.append((re.compile(r"\b(\d{1,2})" + _ORD + r"\s+" + _MON +
                             r"\.?\s*,?\s+(\d{4})\b", re.IGNORECASE), date_uk))
    # ngày 2 tháng 10 năm 2026
    rules.append((re.compile(r"\bngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})\b",
                             re.IGNORECASE), date_vi))

    # "tuần sau" → giữ cụm + neo ngày bắt đầu tuần kế
    def week_next(m: re.Match, today: date) -> str:
        monday = today + timedelta(days=(0 - today.weekday()) % 7 or 7)
        return "tuần sau (bắt đầu %s)" % _fmt(monday)

    rules.append((re.compile(r"tuần\s+sau", re.IGNORECASE), week_next))

    # "tháng sau/trước" → giữ cụm + neo tháng
    def month_next(m: re.Match, today: date) -> str:
        d = _add_months(today, 1)
        return "tháng sau (%s, %d)" % (_VI_MONTH[d.month], d.year)

    rules.append((re.compile(r"tháng\s+sau", re.IGNORECASE), month_next))

    def month_prev(m: re.Match, today: date) -> str:
        d = _add_months(today, -1)
        return "tháng trước (%s, %d)" % (_VI_MONTH[d.month], d.year)

    rules.append((re.compile(r"tháng\s+trước", re.IGNORECASE), month_prev))

    return rules


_RULES = _build_rules()


def normalize_memory(text: str, today: date) -> str:
    """
    Đổi các cụm thời gian tương đối trong `text` thành ngày tuyệt đối,
    tính theo `today`. Câu không chứa cụm nào → trả nguyên văn từng ký tự.

    Deterministic: normalize_memory(t, d) luôn cho cùng kết quả.
    """
    result = text
    for pattern, repl in _RULES:
        result = pattern.sub(lambda m: repl(m, today) if callable(repl) else repl, result)
    result = _drop_duplicate_date_paren(result)
    return result


def _drop_duplicate_date_paren(text: str) -> str:
    """
    Model đôi khi chép thừa "(YYYY-MM-DD)" ngay cạnh ngày đã có trong câu
    ("... vào 2026-09-26 (2026-09-26)."). Xóa parenthetical trùng — chỉ khi
    chính ngày đó đã xuất hiện trước trong câu (parenthetical ghi nhận ngày
    KHÁC, kiểu "(ghi nhận 2026-09-26)", được giữ nguyên).
    """
    def repl(m: re.Match) -> str:
        d = m.group(1)
        before = text[:m.start()]
        return "" if d in before else m.group(0)

    return re.sub(r"\s*\((\d{4}-\d{2}-\d{2})\)", repl, text, count=0)


# ---------------------------------------------------------------------------
# Demo / test — chạy trực tiếp: python memory_normalizer.py
# ---------------------------------------------------------------------------

def _run_demo() -> int:
    today = date(2026, 9, 26)  # thứ Bảy — cố định để test deterministic
    cases = [
        ("User bắt đầu học guitar hôm nay.", "User bắt đầu học guitar 2026-09-26."),
        ("Có buổi học với thầy Nam vào thứ Hai tuần sau.", "Có buổi học với thầy Nam vào 2026-09-28."),
        ("Tối nay tôi có buổi học Ielts.", "Tối 2026-09-26 tôi có buổi học Ielts."),
        ("Hẹn ngày mai nộp báo cáo.", "Hẹn 2026-09-27 nộp báo cáo."),
        ("Hôm qua tôi đã thi xong.", "2026-09-25 tôi đã thi xong."),
        ("Dự kiến 3 ngày nữa nhận hàng.", "Dự kiến 2026-09-29 nhận hàng."),
        ("Kỳ nghỉ 2 tuần nữa mới bắt đầu.", "Kỳ nghỉ 2026-10-10 mới bắt đầu."),
        ("Nhà mở bán sau 2 tháng nữa.", "Nhà mở bán sau 2026-11-26."),
        ("Sự kiện diễn ra trong tuần sau.", "Sự kiện diễn ra trong tuần sau (bắt đầu 2026-09-28)."),
        ("Bảo hành hết tháng sau.", "Bảo hành hết tháng sau (tháng 10, 2026)."),
        ("User học guitar vào 2026-09-26 (2026-09-26).", "User học guitar vào 2026-09-26."),
        ("User đang chờ kết quả (ghi nhận 2026-09-26).", "User đang chờ kết quả (ghi nhận 2026-09-26)."),
        ("Gửi email cho mình nhé.", "Gửi email cho mình nhé."),
        ("Check gmail giúp tôi.", "Check gmail giúp tôi."),
        ("Gặp chủ nhật tuần sau.", "Gặp 2026-10-04."),
        ("Câu này không có mốc thời gian nào cả.", "Câu này không có mốc thời gian nào cả."),
        ("Gặp mẹ周日 không phải thứ tiếng Việt.", "Gặp mẹ周日 không phải thứ tiếng Việt."),
        # --- English ---
        ("User scheduled a C++ session today.", "User scheduled a C++ session 2026-09-26."),
        ("User's IELTS progress: 4-5 band (finished yesterday).",
         "User's IELTS progress: 4-5 band (finished 2026-09-25)."),
        ("Report is due tomorrow.", "Report is due 2026-09-27."),
        ("Meeting with Nam next Monday.", "Meeting with Nam 2026-09-28."),
        ("Deadline in 3 days.", "Deadline 2026-09-29."),
        ("Started the project 2 weeks ago.", "Started the project 2026-09-12."),
        ("Trip planning for next week.", "Trip planning for next week (starting 2026-09-28)."),
        ("Project review next month.", "Project review next month (October 2026)."),
        ("Working late tonight.", "Working late tonight (2026-09-26)."),
        ("No time marker in this English sentence.", "No time marker in this English sentence."),
        ("Portfolio launch date: October 2, 2026.", "Portfolio launch date: 2026-10-02."),
        ("The event is on 2 October 2026.", "The event is on 2026-10-02."),
        ("Meeting Oct 5th, 2026 at noon.", "Meeting 2026-10-05 at noon."),
        ("Họp ngày 10 tháng 12 năm 2026.", "Họp 2026-12-10."),
        ("Ngày 31 tháng 2 năm 2026 không tồn tại.", "Ngày 31 tháng 2 năm 2026 không tồn tại."),
        ("Version 2.0 released May 2026.", "Version 2.0 released May 2026."),
    ]
    failures = 0
    for raw, expected in cases:
        got = normalize_memory(raw, today)
        ok = got == expected
        print("  %s  %r\n%*s→ %r" % ("PASS" if ok else "FAIL", raw, 6, "", got))
        if not ok:
            print("%*s  kỳ vọng: %r" % (6, "", expected))
            failures += 1
    print("\nALL TESTS PASSED" if failures == 0 else f"\n{failures} TEST(S) FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_run_demo())
