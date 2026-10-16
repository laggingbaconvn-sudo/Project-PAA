# -*- coding: utf-8 -*-
"""
Output Router — lớp định tuyến output của Core LLM.

Kiến trúc (theo spec của project):

    User
      ↓
    Core AI / LLM
      ↓
    Output Router
      ├── user_response → User / UI / TTS / ...
      └── memory_input  → memory_selector_input.txt (hàng đợi cho Memory Selector)

NGUYÊN TẮC DUY NHẤT (SRP — single responsibility):
    Router chỉ LÀM MỘT VIỆC: nhận JSON đã có cấu trúc, validate cấu trúc,
    và định tuyến từng output tới đích của nó.

    Router KHÔNG: sinh memory, chấm điểm, lọc, tóm tắt, viết lại, embed,
    truy xuất, hay bất kỳ "trí tuệ" nào. Với cùng một input, output luôn
    giống hệt nhau (deterministic). Nội dung memory là OPAQUE PAYLOAD —
    được ghi nguyên văn từng ký tự.

Cách module khác gọi:

    router = OutputRouter(memory_file="memory_selector_input.txt")
    result = asyncio.run(router.route_output({
        "memory_input": ["User likes dark interfaces."],
        "user_response": "Sounds good.",
    }))
    # result.ok == True  → đã định tuyến xong

    # Nếu caller mới chỉ có chuỗi JSON thô từ LLM:
    result = asyncio.run(router.route_raw(raw_text))

Dependencies:
    - Core router: chỉ stdlib (không bắt buộc thư viện ngoài).
    - httpx: CHỈ cần cho LLMClient (chế độ test độc lập với LLM local).

Cấu hình qua environment variables:
    MEMORY_FILE    đường dẫn file hàng đợi memory (mặc định memory_selector_input.txt)
    LLM_BASE_URL   endpoint OpenAI-compatible cho chế độ standalone (mặc định http://localhost:1234/v1)
    LLM_MODEL      tên model cho chế độ standalone
    LLM_TIMEOUT    timeout giây cho HTTP call (mặc định 120)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

logger = logging.getLogger("output_router")

DEFAULT_MEMORY_FILE = "memory_selector_input.txt"
DEFAULT_LLM_BASE_URL = "http://localhost:1234/v1"
DEFAULT_LLM_TIMEOUT = 120.0


class RoutingError(Exception):
    """Lỗi định tuyến có cấu trúc — caller bắt lỗi này để xử lý."""


# ---------------------------------------------------------------------------
# Kết quả định tuyến
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RouteResult:
    """
    Kết quả của một lần route_output().

    Attributes:
        ok:             True nếu CẢ hai nhánh (user + memory) đều thành công.
        user_response:  Chuỗi reply đã đưa tới user (None nếu payload bị từ chối).
        memory_count:   Số entry memory đã chấp nhận vào hàng đợi (0 nếu không có).
        memory_written: True nếu file hàng đợi được ghi thành công (True cả khi
                        memory_count == 0 — vì "không có gì để ghi" không phải lỗi).
        errors:         Danh sách mô tả lỗi (rỗng khi ok == True).
    """
    ok: bool
    user_response: Optional[str]
    memory_count: int
    memory_written: bool
    errors: List[str] = field(default_factory=list)

    def __str__(self) -> str:  # tiện khi log
        status = "OK" if self.ok else "FAILED"
        return (f"RouteResult[{status}] reply={'yes' if self.user_response is not None else 'none'} "
                f"memories={self.memory_count} written={self.memory_written} errors={self.errors}")


# ---------------------------------------------------------------------------
# Đích nhận user_response (pluggable — không hard-code console)
# ---------------------------------------------------------------------------

UserDestination = Callable[[str], None]
"""Bất kỳ callable nhận một chuỗi user_response. Có thể thay bằng GUI,
WebSocket, TTS, pipeline giọng nói... mà không đụng vào core router."""


class ConsoleDestination:
    """Đích mặc định để test: in ra console. Chỉ dùng khi debug/standalone."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def __call__(self, text: str) -> None:
        if self.enabled:
            print(f"[USER] {text}")


def logging_destination(logger_name: str = "output_router") -> UserDestination:
    """Đích dạng log — phù hợp cho server (tránh làm nhiễu console)."""
    dest_logger = logging.getLogger(logger_name)

    def deliver(text: str) -> None:
        dest_logger.info("user_response routed: %r", text[:200])

    return deliver


# ---------------------------------------------------------------------------
# Core router
# ---------------------------------------------------------------------------

class OutputRouter:
    """
    Định tuyến output của Core LLM tới đích user và hàng đợi memory.

    Khối lượng công việc của class này được cố tình giữ ở mức "ngu":
    validate → gửi reply → ghi memory. Không hơn.
    """

    def __init__(
        self,
        memory_file: Optional[Union[str, Path]] = None,
        user_destinations: Optional[Sequence[UserDestination]] = None,
    ) -> None:
        """
        Args:
            memory_file: đường dẫn file hàng đợi. None → lấy MEMORY_FILE env,
                         vẫn không có → DEFAULT_MEMORY_FILE.
            user_destinations: danh sách đích nhận user_response.
                         None → dùng ConsoleDestination (chế độ test).
        """
        if memory_file is None:
            memory_file = os.environ.get("MEMORY_FILE", DEFAULT_MEMORY_FILE)
        self.memory_file = Path(memory_file)
        self.user_destinations: List[UserDestination] = (
            list(user_destinations) if user_destinations is not None
            else [ConsoleDestination()]
        )

    # -- public API ---------------------------------------------------------

    async def route_output(self, data: Dict[str, Any]) -> RouteResult:
        """
        Nhận payload JSON (dict) từ Core LLM, validate rồi định tuyến.

        Thứ tự thực thi (theo spec):
            validate → send user_response → ghi memory (async, ngoài event loop)

        Returns:
            RouteResult — không raise với payload lỗi; lỗi được mô tả trong
            result.errors để caller tự quyết định hiển thị thế nào.
        """
        errors: List[str] = []
        user_response, memories = self._validate_payload(data, errors)
        if errors:
            logger.warning("Payload rejected: %s", errors)
            return RouteResult(ok=False, user_response=None,
                               memory_count=0, memory_written=False, errors=errors)

        # 1) user-facing đi trước — không chờ memory processing
        reply_ok = await self.send_user_response(user_response)  # type: ignore[arg-type]
        if not reply_ok:
            errors.append("user_response delivery failed (destination raised)")

        # 2) memory write — qua thread để không block event loop
        memory_written = True
        if memories:
            memory_written = await self.write_memory_input(memories)
            if not memory_written:
                errors.append(f"failed to append {len(memories)} entry(ies) to {self.memory_file}")

        return RouteResult(
            ok=reply_ok and memory_written,
            user_response=user_response,
            memory_count=len(memories),
            memory_written=memory_written,
            errors=errors,
        )

    async def route_raw(self, raw: str) -> RouteResult:
        """
        Tiện ích cho caller chỉ có chuỗi JSON thô từ LLM.

        Parse JSON an toàn: parse fail → RouteResult lỗi, KHÔNG ghi memory,
        KHÔNG bịa user_response. json.loads là thao tác deterministic thuần,
        không phải "trí tuệ" — SRP vẫn được giữ nguyên.
        """
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("Malformed JSON rejected: %s", exc)
            return RouteResult(
                ok=False, user_response=None, memory_count=0, memory_written=False,
                errors=[f"malformed JSON: {exc} at position {exc.pos}"],
            )
        if not isinstance(data, dict):
            return RouteResult(
                ok=False, user_response=None, memory_count=0, memory_written=False,
                errors=[f"top-level JSON must be an object, got {type(data).__name__}"],
            )
        return await self.route_output(data)

    async def send_user_response(self, text: str) -> bool:
        """Đưa user_response tới toàn bộ destination. Không sửa nội dung."""
        ok = True
        for dest in self.user_destinations:
            try:
                dest(text)
            except Exception:  # một destination chết không được làm sập router
                logger.exception("user destination %r failed", getattr(dest, "__name__", dest))
                ok = False
        return ok

    async def write_memory_input(self, entries: Sequence[str]) -> bool:
        """
        Append từng entry làm ĐÚNG MỘT DÒNG vào file hàng đợi (UTF-8, append-only).

        Ghi thành công toàn bộ hoặc không ghi gì (all-or-nothing): nếu bất kỳ
        entry nào vi phạm hợp đồng (chứa xuống dòng — sẽ phá "mỗi entry một
        dòng"), cả lô bị từ chối với lỗi rõ ràng thay vì bị "sửa hộ".
        """
        for i, entry in enumerate(entries):
            if "\n" in entry or "\r" in entry:
                logger.warning("Memory entry rejected (contains newline): index %d", i)
                return False
        try:
            await asyncio.to_thread(self._append_lines, entries)
            return True
        except (PermissionError, OSError) as exc:
            logger.error("Memory file write failed: %s", exc)
            return False

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _validate_payload(
        data: Dict[str, Any], errors: List[str]
    ) -> tuple[Optional[str], List[str]]:
        """
        Validate schema. Trả về (user_response, memories) hoặc (None, []) kèm
        lỗi trong `errors`. Từ chối gắt: thiếu key, sai type, entry không phải
        string. Field lạ bị bỏ qua (không crash).
        """
        if not isinstance(data, dict):
            errors.append(f"payload must be a dict, got {type(data).__name__}")
            return None, []

        memories_raw = data.get("memory_input")
        if memories_raw is None:
            errors.append("missing required field: memory_input")
        elif not isinstance(memories_raw, list):
            errors.append(f"memory_input must be a list, got {type(memories_raw).__name__}")
        else:
            for i, item in enumerate(memories_raw):
                if not isinstance(item, str):
                    errors.append(f"memory_input[{i}] must be a string, got {type(item).__name__}")

        response_raw = data.get("user_response")
        if response_raw is None:
            errors.append("missing required field: user_response")
        elif not isinstance(response_raw, str):
            errors.append(f"user_response must be a string, got {type(response_raw).__name__}")

        if errors:
            return None, []

        memories = list(memories_raw)  # type: ignore[arg-type]
        if not response_raw:  # type: ignore[arg-type]
            logger.warning("user_response is empty string — routing as-is (opaque payload)")
        return response_raw, memories  # type: ignore[return-value]

    def _append_lines(self, entries: Sequence[str]) -> None:
        """Đồng bộ, chạy trong thread riêng qua asyncio.to_thread."""
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.memory_file, "a", encoding="utf-8") as f:
            for entry in entries:
                f.write(entry + "\n")
        logger.info("Appended %d memory entry(ies) to %s", len(entries), self.memory_file)


# ---------------------------------------------------------------------------
# LLM client tối giản — CHỈ cho chạy test độc lập, core router không phụ thuộc
# ---------------------------------------------------------------------------

class LLMClient:
    """
    Client HTTP tối giản cho endpoint OpenAI-compatible (LM Studio, llama.cpp
    server, Ollama với /v1, v.v.). Dùng để test Router standalone — không phải
    phần bắt buộc của kiến trúc.

    Cấu hình qua env: LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        try:
            import httpx  # import muộn: core router không cần httpx nếu không dùng client
        except ImportError as exc:
            raise RoutingError(
                "LLMClient requires httpx (pip install httpx). "
                "The OutputRouter core itself has no external dependencies."
            ) from exc
        self._httpx = httpx
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", DEFAULT_LLM_BASE_URL)).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "local-model")
        self.timeout = float(timeout or os.environ.get("LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT))

    async def complete(self, messages: List[Dict[str, str]]) -> str:
        """Gửi hội thoại, trả về text của model. Raise httpx/HTTPError khi lỗi."""
        async with self._httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                json={"model": self.model, "messages": messages, "temperature": 0.2},
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# Demo / test — chạy trực tiếp: python output_router.py
# ---------------------------------------------------------------------------

def _run_demo() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    demo_file = Path("memory_selector_input.demo.txt")

    async def demo() -> int:
        if demo_file.exists():
            demo_file.unlink()
        router = OutputRouter(memory_file=demo_file, user_destinations=[ConsoleDestination()])
        failures = 0

        def check(name: str, cond: bool) -> None:
            nonlocal failures
            print(f"  {'PASS' if cond else 'FAIL'} — {name}")
            if not cond:
                failures += 1

        # Test 1 — Normal output
        print("Test 1 — Normal output")
        r1 = await router.route_output({
            "memory_input": [
                "User is building a local AI system.",
                "User prefers modular architecture.",
            ],
            "user_response": "That architecture makes sense.",
        })
        lines = demo_file.read_text(encoding="utf-8").splitlines()
        check("reply routed", r1.user_response == "That architecture makes sense.")
        check("2 memories written verbatim", lines == [
            "User is building a local AI system.",
            "User prefers modular architecture.",
        ])

        # Test 2 — No memory: file KHÔNG đổi
        print("Test 2 — No memory")
        before = demo_file.read_text(encoding="utf-8")
        r2 = await router.route_output({"memory_input": [], "user_response": "Hello!"})
        check("empty queue → file untouched", demo_file.read_text(encoding="utf-8") == before)
        check("memory_written still True (nothing to write ≠ error)", r2.memory_written)

        # Test 3 — Invalid JSON: không ghi gì, lỗi có cấu trúc, không crash
        print("Test 3 — Invalid JSON")
        r3 = await router.route_raw('{"memory_input": ["broken...')
        check("rejected with error", not r3.ok and any("malformed" in e for e in r3.errors))
        check("nothing written", demo_file.read_text(encoding="utf-8") == before)

        # Test 4 — Invalid schema: memory_input sai type
        print("Test 4 — Invalid schema")
        r4 = await router.route_output({"memory_input": "This should be a list.",
                                        "user_response": "Hello"})
        check("rejected, nothing written", not r4.ok and not r4.memory_written)
        check("no reply routed on schema violation", r4.user_response is None)

        # Test 5 — Unicode (tiếng Việt): UTF-8 nguyên vẹn
        print("Test 5 — Unicode / Vietnamese")
        r5 = await router.route_output({
            "memory_input": ["User thích làm việc với giao diện tối.", "User đang ở Việt Nam 🇻🇳"],
            "user_response": "Chào buổi sáng bro =))",
        })
        tail = demo_file.read_text(encoding="utf-8").splitlines()[-2:]
        check("Vietnamese + emoji preserved verbatim", tail == [
            "User thích làm việc với giao diện tối.",
            "User đang ở Việt Nam 🇻🇳",
        ])

        print()
        print(f"Demo memory file: {demo_file.resolve()}")
        print("ALL TESTS PASSED" if failures == 0 else f"{failures} TEST(S) FAILED")
        return 0 if failures == 0 else 1

    return asyncio.run(demo())


if __name__ == "__main__":
    raise SystemExit(_run_demo())
