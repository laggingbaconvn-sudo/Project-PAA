# -*- coding: utf-8 -*-
"""
browser_channel.py — Standalone Lookup & Browser Automation Channel for Project PPA

NGUYÊN TẮC THIẾT KẾ:
1. KÊNH ĐỘC LẬP HOÀN TOÀN (DECOUPLED FROM AI):
   - AI không tự động nối dây vào mạng hoặc tự tiện duyệt web.
   - AI hoặc người vận hành chỉ tương tác thông qua lệnh rõ ràng (Command Interface hoặc CLI).
2. TÍNH NĂNG CỐT LÕI:
   - TrustedClock: Đồng bộ thời gian thực chuẩn từ Date Header của các website chính thống.
   - Web Search: Tìm kiếm thông tin qua DuckDuckGo HTML/XPath (không tốn API key, zero tracking).
   - Web Fetch & Content Extractor: Tải trang web, lọc sạch mã độc, script, CSS, quảng cáo;
     chỉ trả về nội dung text/markdown súc tích và tiêu đề.
   - Command Dispatcher: Nhận và thực thi lệnh dạng text (SEARCH, FETCH, OPEN, TIME, STATUS, HELP).
"""

import json
import logging
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional

import lxml.html

logger = logging.getLogger("browser_channel")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_FILE = os.path.join(ROOT, "data", "clock_state.json")

# Website uy tín lấy thời gian chuẩn
TIME_HOSTS = [
    "https://www.google.com",
    "https://www.cloudflare.com",
    "https://www.microsoft.com",
]
SYNC_TIMEOUT = 5

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)


# =============================================================================
# 1. TRUSTED CLOCK (ĐỒNG HỒ TIN CẬY)
# =============================================================================

def web_time() -> Optional[float]:
    """Lấy thời gian từ Date Header của các server lớn. Trả về epoch seconds."""
    for host in TIME_HOSTS:
        try:
            req = urllib.request.Request(host, method="HEAD", headers={"User-Agent": DEFAULT_USER_AGENT})
            with urllib.request.urlopen(req, timeout=SYNC_TIMEOUT) as r:
                date_hdr = r.headers.get("Date")
                if date_hdr:
                    return parsedate_to_datetime(date_hdr).timestamp()
        except Exception:
            continue
    return None


class TrustedClock:
    """
    Đồng hồ tin cậy: Đồng bộ web khi khởi động -> đếm nhịp bằng time.monotonic().
    Chống tua ngược thời gian máy tính (Monotonic anti-rollback guard).
    """

    def __init__(self):
        self.source = "local"
        self.epoch = time.time()
        self._mono = time.monotonic()
        self._load_guard()
        web = web_time()
        if web is not None:
            self.epoch = web
            self.source = "web"
            self._mono = time.monotonic()
        self.save()

    def _load_guard(self) -> None:
        """Nếu đồng hồ máy tính bị lùi quá khứ so với mốc đã lưu -> tiếp tục đếm từ mốc cũ."""
        try:
            with open(STATE_FILE, encoding="utf-8") as f:
                last = json.load(f)["last_epoch"]
            if time.time() < last:
                self.epoch = last
                self._mono = time.monotonic()
        except (OSError, ValueError, KeyError):
            pass

    def save(self) -> None:
        try:
            os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump({"last_epoch": self.now()}, f)
        except OSError:
            pass

    def now(self) -> float:
        """Thời gian thực hiện tại (epoch seconds) — không bao giờ chạy lùi."""
        return self.epoch + (time.monotonic() - self._mono)

    def resync(self) -> str:
        """Thử đồng bộ lại giờ từ web."""
        web = web_time()
        if web is not None:
            self.epoch = web
            self.source = "web"
            self._mono = time.monotonic()
        self.save()
        return self.source

    def info(self) -> Dict[str, Any]:
        """Payload cho API /api/time."""
        return {"epoch_ms": int(self.now() * 1000), "source": self.source}

    def short_time(self) -> str:
        """Giờ định dạng HH:MM."""
        return datetime.fromtimestamp(self.now()).strftime("%H:%M")

    def temporal_line(self) -> str:
        """Dòng định vị thời gian chuẩn cắm vào prompt hệ thống."""
        now = self.now()
        local = datetime.fromtimestamp(now)
        utc = datetime.fromtimestamp(now, tz=timezone.utc).replace(tzinfo=None)
        off = local - utc
        sign = "+" if off.total_seconds() >= 0 else "-"
        total_min = int(abs(off).total_seconds()) // 60
        return (
            "Current time: %s (UTC%s%02d:%02d). This is the AUTHORITATIVE time, "
            "refreshed every turn — any time mentioned earlier in this conversation "
            "is outdated; always answer time questions from THIS line."
            % (local.strftime("%H:%M"), sign, total_min // 60, total_min % 60)
        )


# =============================================================================
# 2. STANDALONE BROWSER CHANNEL (TRÌNH DUYỆT TỰ HÀNH QUA LỆNH)
# =============================================================================

class BrowserChannel:
    """
    Trình duyệt độc lập (Headless Browser Tool):
    - Hoạt động qua lệnh hoặc API gọi hàm.
    - Hoàn toàn KHÔNG tự ý kết nối vào model AI.
    - Cung cấp: search(query), fetch(url), execute_command(cmd).
    """

    def __init__(self, user_agent: str = DEFAULT_USER_AGENT, default_timeout: int = 12):
        self.user_agent = user_agent
        self.default_timeout = default_timeout
        self.clock = TrustedClock()

    def search(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        """
        Tìm kiếm web bằng DuckDuckGo qua giao thức HTML & XPath thuần.
        Không yêu cầu API key, loại bỏ tracking URL.
        """
        clean_query = query.strip()
        if not clean_query:
            return []

        search_url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote_plus(clean_query)}"
        req = urllib.request.Request(search_url, headers={"User-Agent": self.user_agent})

        try:
            with urllib.request.urlopen(req, timeout=self.default_timeout) as resp:
                html_data = resp.read().decode("utf-8", errors="ignore")
        except Exception as e:
            logger.warning("BrowserChannel search error: %s", e)
            return [{"error": f"Search failed: {e}", "query": clean_query}]

        try:
            tree = lxml.html.fromstring(html_data)
        except Exception as e:
            return [{"error": f"HTML parse error: {e}", "query": clean_query}]

        results: List[Dict[str, str]] = []
        result_nodes = tree.xpath("//div[contains(@class, 'result') and not(contains(@class, 'result--no-result'))]")

        for r in result_nodes:
            main_a = r.xpath(".//a[@class='result__a']")
            snippet_nodes = r.xpath(".//a[contains(@class, 'result__snippet')] | .//td[contains(@class, 'result-snippet')]")

            if main_a:
                title = main_a[0].text_content().strip()
                link = main_a[0].get("href", "")

                # Giải mã liên kết redirect của DuckDuckGo (uddg=...)
                if "uddg=" in link:
                    m = re.search(r"uddg=([^&]+)", link)
                    if m:
                        link = urllib.parse.unquote(m.group(1))

                snippet = snippet_nodes[0].text_content().strip() if snippet_nodes else ""

                if link and not link.startswith("//"):
                    results.append({
                        "title": title,
                        "url": link,
                        "snippet": snippet,
                    })
                    if len(results) >= max_results:
                        break

        return results

    def fetch(self, url: str, max_chars: int = 4000) -> Dict[str, Any]:
        """
        Tải nội dung trang web, bóc tách văn bản sạch (loại bỏ script, style, nav, ads).
        Trả về tiêu đề và nội dung văn bản súc tích.
        """
        clean_url = url.strip()
        if not (clean_url.startswith("http://") or clean_url.startswith("https://")):
            return {"error": "Invalid URL protocol (must be http:// or https://)", "url": clean_url}

        req = urllib.request.Request(
            clean_url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9,vi;q=0.8",
            }
        )

        try:
            with urllib.request.urlopen(req, timeout=self.default_timeout) as resp:
                content_type = resp.headers.get("Content-Type", "")
                if "text/html" not in content_type and "text/plain" not in content_type:
                    return {
                        "error": f"Unsupported Content-Type: {content_type}",
                        "url": clean_url,
                        "status_code": resp.status,
                    }
                html_bytes = resp.read()
                html_text = html_bytes.decode("utf-8", errors="replace")
                status_code = resp.status
        except Exception as e:
            logger.warning("BrowserChannel fetch error for %s: %s", clean_url, e)
            return {"error": f"Fetch failed: {e}", "url": clean_url}

        try:
            tree = lxml.html.fromstring(html_text)
            # Loại bỏ các thẻ không chứa nội dung chính
            for tag in tree.xpath(
                "//script | //style | //nav | //header | //footer | "
                "//aside | //svg | //noscript | //iframe | //form"
            ):
                tag.drop_tree()

            title = (tree.findtext(".//title") or "").strip()

            # Lấy các đoạn text văn bản chính
            raw_text = tree.text_content()
            lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
            clean_text = "\n\n".join(lines)

            truncated = False
            if len(clean_text) > max_chars:
                clean_text = clean_text[:max_chars].rsplit(" ", 1)[0] + "\n\n[... Truncated by BrowserChannel ...]"
                truncated = True

            return {
                "status": "success",
                "status_code": status_code,
                "url": clean_url,
                "title": title or "No Title",
                "content": clean_text,
                "length": len(clean_text),
                "truncated": truncated,
                "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        except Exception as e:
            return {"error": f"Content processing failed: {e}", "url": clean_url}

    def execute_command(self, command_str: str) -> str:
        """
        BỘ ĐIỀU PHỐI LỆNH (COMMAND DISPATCHER):
        Thực thi các lệnh dạng văn bản và trả về JSON chuẩn:
        - SEARCH <query>
        - FETCH <url> hoặc OPEN <url>
        - TIME
        - STATUS
        - HELP
        """
        cmd_text = command_str.strip()
        if not cmd_text:
            return json.dumps({"error": "Empty command", "status": "error"}, ensure_ascii=False)

        parts = cmd_text.split(None, 1)
        action = parts[0].upper()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if action in ("SEARCH", "FIND", "GO"):
            if not arg:
                return json.dumps({"error": "Missing search query. Usage: SEARCH <query>", "status": "error"})
            results = self.search(arg, max_results=5)
            return json.dumps({"action": "search", "query": arg, "count": len(results), "results": results}, ensure_ascii=False, indent=2)

        elif action in ("FETCH", "OPEN", "VISIT", "GET"):
            if not arg:
                return json.dumps({"error": "Missing URL. Usage: FETCH <url>", "status": "error"})
            page = self.fetch(arg)
            return json.dumps({"action": "fetch", "url": arg, "data": page}, ensure_ascii=False, indent=2)

        elif action == "TIME":
            return json.dumps({
                "action": "time",
                "trusted_time": self.clock.temporal_line(),
                "short_time": self.clock.short_time(),
                "source": self.clock.source,
                "epoch": self.clock.now(),
            }, ensure_ascii=False, indent=2)

        elif action == "STATUS":
            return json.dumps({
                "action": "status",
                "browser_engine": "lxml-xpath-headless",
                "connected_to_ai": False,  # Luôn độc lập theo đặc tả
                "trusted_clock_source": self.clock.source,
                "status": "ready",
            }, ensure_ascii=False, indent=2)

        elif action in ("HELP", "?"):
            return json.dumps({
                "action": "help",
                "commands": [
                    {"cmd": "SEARCH <query>", "desc": "Tìm kiếm web ẩn danh qua DuckDuckGo"},
                    {"cmd": "FETCH <url>", "desc": "Tải và trích xuất nội dung văn bản sạch của trang web"},
                    {"cmd": "TIME", "desc": "Đọc thời gian thực chuẩn hóa từ máy chủ chính thống"},
                    {"cmd": "STATUS", "desc": "Kiểm tra tình trạng trình duyệt độc lập"},
                ]
            }, ensure_ascii=False, indent=2)

        else:
            return json.dumps({
                "error": f"Unknown command '{action}'. Type HELP for available commands.",
                "status": "error"
            }, ensure_ascii=False)


# Khởi tạo singleton instance
browser_channel = BrowserChannel()


# =============================================================================
# 3. CLI ENTRYPOINT (CHẠY TRỰC TIẾP TỪ DÒNG LỆNH)
# =============================================================================

def main():
    """Hỗ trợ gọi lệnh trực tiếp từ Terminal / PowerShell."""
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python -m core.browser_channel search <query>")
        print("  python -m core.browser_channel fetch <url>")
        print("  python -m core.browser_channel time")
        print("  python -m core.browser_channel cmd <command_string>")
        sys.exit(0)

    subcmd = sys.argv[1].lower()
    arg = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else ""

    if subcmd == "search":
        res = browser_channel.search(arg)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif subcmd in ("fetch", "open"):
        res = browser_channel.fetch(arg)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif subcmd == "time":
        print(browser_channel.execute_command("TIME"))
    elif subcmd == "cmd":
        print(browser_channel.execute_command(arg))
    else:
        print(browser_channel.execute_command(" ".join(sys.argv[1:])))


if __name__ == "__main__":
    main()
