# -*- coding: utf-8 -*-
"""
tier1_orchestrators/cli_orchestrator.py — Command-line Interface Orchestrator for Project PAA (Tier 1)

Dispatches global CLI commands:
- paa           : Start PAA in ultra-fast Standby mode and open browser
- paa start     : Start server
- paa auto      : Start server and automatically load largest local GGUF model
- paa status    : Check server, engine, and VRAM status
- paa open      : Open web interface in default browser
- paa keys      : Inspect and manage API keys
- paa download  : Check or download Gatekeeper SLM model weights
- paa stop      : Gracefully stop running server
- paa shortcut  : Recreate Desktop shortcut
"""

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
import webbrowser

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER_URL = "http://127.0.0.1:8787"


def is_server_running(timeout: float = 1.5) -> bool:
    try:
        req = urllib.request.Request(f"{SERVER_URL}/api/status")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def get_server_status() -> dict:
    try:
        req = urllib.request.Request(f"{SERVER_URL}/api/status")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


_BANNER_PALETTE = {
    "0": None,              # Transparent / terminal background
    "1": (253, 224, 210),   # #FDE0D2
    "2": (232, 168, 137),   # #E8A889
    "3": (42, 29, 27),      # #2A1D1B
    "4": (90, 53, 44),      # #5A352C
    "5": (248, 250, 252),   # #F8FAFC
    "6": (203, 213, 225),   # #CBD5E1
    "7": (153, 27, 27),     # #991B1B
    "8": (239, 68, 68),     # #EF4444
    "9": (249, 115, 22),    # #F97316
    "A": (250, 204, 21),    # #FACC15
}

_BANNER_GRID = (
    "000000000000000000000000",
    "000000333333333000000000",
    "000333344333333333000000",
    "033347777777788333333000",
    "346678888888888866333330",
    "456788833388888885663333",
    "556888333338888855566333",
    "556889333339999955566033",
    "556999333399999996650003",
    "5559999889999AAA95550000",
    "055999988AAAAAA995500000",
    "0555999AAAAAAAA955500000",
    "005559AAAAAAAA9555000000",
    "00055559AAAA955550003300",
    "000005555555555000000330",
    "000000000000000000000000",
)


def render_paa_banner(indent: str = "  ") -> str:
    """Render the 24x16 PAA pixel-art eye banner using ANSI TrueColor half-blocks."""
    lines = []
    for y in range(0, len(_BANNER_GRID), 2):
        top_row = _BANNER_GRID[y]
        bot_row = _BANNER_GRID[y + 1] if (y + 1) < len(_BANNER_GRID) else ("0" * len(top_row))
        parts = [indent]
        for ch_top, ch_bot in zip(top_row, bot_row):
            c_top = _BANNER_PALETTE.get(ch_top)
            c_bot = _BANNER_PALETTE.get(ch_bot)
            if c_top is None and c_bot is None:
                parts.append("\x1b[0m ")
            elif c_top is None:
                parts.append(f"\x1b[38;2;{c_bot[0]};{c_bot[1]};{c_bot[2]};49m▄")
            elif c_bot is None:
                parts.append(f"\x1b[38;2;{c_top[0]};{c_top[1]};{c_top[2]};49m▀")
            else:
                parts.append(
                    f"\x1b[38;2;{c_top[0]};{c_top[1]};{c_top[2]};"
                    f"48;2;{c_bot[0]};{c_bot[1]};{c_bot[2]}m▀"
                )
        parts.append("\x1b[0m")
        lines.append("".join(parts))
    return "\n".join(lines)


def print_paa_banner() -> None:
    """Print the PAA pixel-art banner cleanly to stdout."""
    print()
    print(render_paa_banner())
    print("  \x1b[1mPROJECT PAA\x1b[0m — Personal AI Assistant (v0.9)\n")


def cmd_start(auto_model: bool = False) -> None:
    print_paa_banner()

    if is_server_running():
        st = get_server_status()
        mode_str = st.get("mode", "standby").upper() if st else "ONLINE"
        vram_str = st.get("vram_status", "") if st else ""
        print(f"[!] Project PAA server is already running at: {SERVER_URL}")
        print(f"    Engine Status: {mode_str} ({vram_str})")
        print("    Opening web browser...")
        webbrowser.open(SERVER_URL)
        return

    env = dict(os.environ)
    if auto_model:
        env["MA_AUTO_START"] = "1"
        print("[*] Auto Mode selected: Will automatically load the largest Local Model on launch.")
    else:
        print("[*] Standby Mode selected")
        print("    Select a local model or Cloud API anytime from the Web UI.")

    # Check and pre-warm Gatekeeper SLM via Tier 2
    try:
        try:
            from tier2_domain_logic.memory.gatekeeper import (
                ensure_gatekeeper_model,
                is_gatekeeper_installed,
            )
        except ImportError:
            from MemoryModule.gatekeeper import (
                ensure_gatekeeper_model,
                is_gatekeeper_installed,
            )

        if not is_gatekeeper_installed():
            print("[*] Gatekeeper SLM model not found locally.")
            print("[*] Auto-downloading Gatekeeper weights (~506 MB) for first-time launch...")
            ensure_gatekeeper_model(verbose=True)
    except Exception as exc:
        print(f"[!] Note on Gatekeeper check: {exc}")

    server_script = os.path.join(ROOT_DIR, "server.py")
    try:
        # Run server directly in the current console
        subprocess.run([sys.executable, "-u", server_script], cwd=ROOT_DIR, env=env)
    except KeyboardInterrupt:
        print("\n[*] Project PAA stopped.")


def cmd_status() -> None:
    print("=" * 60)
    print("  PROJECT PAA — System Status")
    print("=" * 60)
    st = get_server_status()
    if not st:
        print("Status: OFFLINE (Server is not running)")
        print("Type 'paa' or 'paa start' to launch.")
        return

    running = st.get("running", False)
    mode = st.get("mode", "standby").upper()
    vram = st.get("vram_status", "0% VRAM (Standby)")
    model = st.get("model") or "None"
    turns = st.get("turns", 0)
    ctx = st.get("context_window_size", 18)

    print(f"Server Status     : ONLINE ({SERVER_URL})")
    print(f"Engine Mode       : {mode}")
    print(f"Current Model     : {model}")
    print(f"VRAM Usage        : {vram}")
    print(f"Session Turns     : {turns} turns")
    print(f"Context Window    : {ctx} messages ({ctx // 2} conversational turns)")


def cmd_open() -> None:
    if not is_server_running():
        print("[!] Server is not running. Type 'paa' to start and launch the browser.")
        return
    print(f"Opening {SERVER_URL}...")
    webbrowser.open(SERVER_URL)


def cmd_stop() -> None:
    if not is_server_running():
        print("[*] Server is not currently running.")
        return
    try:
        req = urllib.request.Request(
            f"{SERVER_URL}/api/shutdown",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=3.0)
        print("[OK] Shutdown signal sent successfully.")
    except Exception as e:
        print(f"[!] Error during shutdown: {e}")


def cmd_keys() -> None:
    key_file = (
        os.path.join(ROOT_DIR, "tier4_storage", "api_keys", "keys.txt")
        if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "api_keys", "keys.txt"))
        else os.path.join(ROOT_DIR, "API key", "keys.txt")
    )
    print("=" * 60)
    print("  PROJECT PAA — API Key Management")
    print("=" * 60)
    print(f"Storage File: {key_file}")
    print("SECURITY: This file is 100% ignored by .gitignore and will never be committed.")
    print("-" * 60)

    try:
        try:
            from tier2_domain_logic.engines.key_manager import get_masked_keys
        except ImportError:
            from core.key_manager import get_masked_keys

        keys = get_masked_keys()
        for prov, info in keys.items():
            status = f"CONFIGURED ({info['masked_key']})" if info["configured"] else "NO KEY"
            print(f"  - {prov.upper():12}: {status:25} [Default: {info['model']}]")
    except Exception as e:
        print(f"  Error reading keys: {e}")

    print("-" * 60)
    print(f"Opening keys file '{key_file}' in Notepad for editing...")
    try:
        subprocess.Popen(["notepad.exe", key_file])
    except Exception:
        pass


def cmd_shortcut() -> None:
    ps_cmd = (
        "$WshShell = New-Object -ComObject WScript.Shell; "
        "$desktop = [Environment]::GetFolderPath('Desktop'); "
        "$Shortcut = $WshShell.CreateShortcut(\"$desktop\\Project PAA.lnk\"); "
        f"$Shortcut.TargetPath = '{os.path.join(ROOT_DIR, 'run.bat')}'; "
        f"$Shortcut.WorkingDirectory = '{ROOT_DIR}'; "
        "$Shortcut.Description = 'Project PAA — Personal AI Assistant with Long-term Memory'; "
        "$Shortcut.Save(); "
        "Write-Host '[OK] Desktop shortcut \"Project PAA\" created successfully!'"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd])


def cmd_download() -> None:
    print("=" * 60)
    print("  PROJECT PAA — VGFP-54M Feature Extractor Check")
    print("=" * 60)
    try:
        try:
            from tier2_domain_logic.memory.vgfp import is_vgfp_installed, resolve_vgfp_model_path
        except ImportError:
            from MemoryModule import is_vgfp_installed, resolve_vgfp_model_path

        p = resolve_vgfp_model_path()
        if is_vgfp_installed():
            print("[OK] VGFP-54M model is installed:")
            print(f"     Path: {p}")
            print(f"     Size: {os.path.getsize(p):,} bytes")
            return
        print("[!] VGFP-54M weights not found.")
        print(f"    Expected path: {p}")
    except Exception as e:
        print(f"[!] Error: {e}")


def cmd_slash(line: str, engine=None) -> int:
    """Execute a single slash command line in CLI (USER privilege, TTY source)."""
    from tier2_domain_logic.chat import CallerRole, ChatSlashEngine

    clean = (line or "").strip()
    if not clean:
        print("Command FAILED [EMPTY]: Empty command line.")
        return 1

    owns_engine = engine is None
    active_engine = engine or ChatSlashEngine()
    try:
        report = active_engine.execute_line(clean, role=CallerRole.USER, source="TTY")
        output = report.format_output()
        if output:
            print(output)
        return 0 if report.ok else 1
    finally:
        if owns_engine:
            active_engine.shutdown()


def cmd_terminal(input_fn=None) -> int:
    """Launch interactive 'PAA>' slash terminal REPL."""
    from tier2_domain_logic.chat import ChatSlashEngine

    reader = input_fn or input
    engine = ChatSlashEngine()
    print("PAA Slash Terminal (type '/time' or 'exit' to quit)")
    try:
        while True:
            try:
                raw = reader("PAA> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            line = (raw or "").strip()
            if not line:
                continue
            if line.lower() in ("exit", "quit", "/exit", "/quit"):
                break
            cmd_slash(line, engine=engine)
    finally:
        engine.shutdown()
    return 0


def print_help() -> None:
    print("""
Usage for 'paa':
  paa                Start server (Standby 0% VRAM) & automatically open browser
  paa start          Start server
  paa auto           Start server & auto-load largest Local GGUF Model
  paa status         Inspect server status, active engine, and VRAM usage
  paa open           Open Web UI in browser
  paa keys           View API key status & open 'API key/keys.txt'
  paa download       Check or download Gatekeeper SLM model weights
  paa stop           Shut down running server
  paa shortcut       Recreate Desktop shortcut icon
  paa /<cmd>         Execute a slash command directly (e.g. paa /time)
  paa cmd <line>     Execute a slash command line via the Chat processor
  paa terminal       Launch interactive PAA> slash command REPL (aliases: shell, repl)
  paa --help         Display this help message
""")


def main(argv=None) -> None:
    args = sys.argv[1:] if argv is None else list(argv)
    if not args or args[0] in ("start", "run"):
        cmd_start(auto_model=False)
    elif args[0] == "auto":
        cmd_start(auto_model=True)
    elif args[0] in ("status", "info"):
        cmd_status()
    elif args[0] in ("open", "ui", "web"):
        cmd_open()
    elif args[0] in ("stop", "kill", "down"):
        cmd_stop()
    elif args[0] in ("keys", "key", "api"):
        cmd_keys()
    elif args[0] in ("download", "setup", "fetch"):
        cmd_download()
    elif args[0] in ("shortcut", "icon", "desktop"):
        cmd_shortcut()
    elif args[0] in ("terminal", "shell", "repl"):
        cmd_terminal()
    elif args[0] == "cmd":
        if len(args) < 2:
            print("Missing slash command after 'cmd'. Example: paa cmd /time")
            return
        cmd_slash(" ".join(args[1:]))
    elif args[0].startswith("/"):
        cmd_slash(" ".join(args))
    elif args[0] == "banner":
        print_paa_banner()
    elif args[0] in ("-h", "--help", "help"):
        print_help()
    else:
        print(f"Unknown command: '{args[0]}'")
        print_help()


if __name__ == "__main__":
    main()
