#!/usr/bin/env python3
"""
dashboard.py
============
Interactive terminal GUI for the AI Stonks V2 trading pipeline.

Provides a curses-based menu system to:
  • Run the FinRL-X Auto-Training Pipeline (Phases 1-4)
  • Start the Paper Trading Simulation
  • Open the Terminal Telemetry Dashboard
  • Start the MCP Server
  • Run System Diagnostics (Check APIs & Servers)
  • View captured output logs

Usage:
    python dashboard.py
"""

import os
import sys
import curses
import subprocess
import threading
import time
import glob
import json
import webbrowser
import logging
from curses import textpad
from datetime import datetime
from threading import Lock

# Windows console compat for UI drawing
if sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

# ---------------------------------------------------------------------------
# Path Setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# Check if script is run within .venv, else use system python or .venv python
VENV_PYTHON  = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")
if os.name != 'nt':
    VENV_PYTHON = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")

LOGS_DIR     = os.path.join(PROJECT_ROOT, "logs")

os.makedirs(LOGS_DIR, exist_ok=True)
SESSION_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
SESSION_LOG  = os.path.join(LOGS_DIR, f"session_{SESSION_TIMESTAMP}.log")

# Use venv python if available, otherwise system python
if not os.path.exists(VENV_PYTHON):
    VENV_PYTHON = sys.executable


# ═══════════════════════════════════════════════════════════════════════════
# Color Pairs
# ═══════════════════════════════════════════════════════════════════════════

COLOR_HEADER   = 1
COLOR_MENU     = 2
COLOR_SUCCESS  = 3
COLOR_ERROR    = 4
COLOR_WARNING  = 5
COLOR_INFO     = 6
COLOR_ACCENT   = 7
COLOR_DIM      = 8
COLOR_HIGHLIGHT = 9
COLOR_TITLE    = 10


def init_colors():
    """Initialize all curses color pairs."""
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(COLOR_HEADER,    curses.COLOR_BLACK,   curses.COLOR_CYAN)
    curses.init_pair(COLOR_MENU,      curses.COLOR_CYAN,    -1)
    curses.init_pair(COLOR_SUCCESS,   curses.COLOR_GREEN,   -1)
    curses.init_pair(COLOR_ERROR,     curses.COLOR_RED,     -1)
    curses.init_pair(COLOR_WARNING,   curses.COLOR_YELLOW,  -1)
    curses.init_pair(COLOR_INFO,      curses.COLOR_CYAN,    -1)
    curses.init_pair(COLOR_ACCENT,    curses.COLOR_MAGENTA, -1)
    curses.init_pair(COLOR_DIM,       curses.COLOR_WHITE,   -1)
    curses.init_pair(COLOR_HIGHLIGHT, curses.COLOR_BLACK,   curses.COLOR_GREEN)
    curses.init_pair(COLOR_TITLE,     curses.COLOR_BLACK,   curses.COLOR_MAGENTA)


# ═══════════════════════════════════════════════════════════════════════════
# Global State
# ═══════════════════════════════════════════════════════════════════════════


CONFIG_FILE  = os.path.join(PROJECT_ROOT, "dashboard_config.json")

class AppConfig:
    """Holds user configuration and default test parameters."""
    def __init__(self):
        self.auto_run = False
        self.rl_train_steps = "5000000"
        self.rl_fine_tune_steps = "10000"
        self.pt_hours = "8.0"
        self.pt_interval = "60"

    def load(self):
        if os.path.exists(CONFIG_FILE):
            try:
                import json
                with open(CONFIG_FILE, 'r', encoding="utf-8") as f:
                    data = json.load(f)
                    for k, v in data.items():
                        if hasattr(self, k):
                            setattr(self, k, v)
            except Exception:
                pass

    def save(self):
        try:
            import json
            with open(CONFIG_FILE, 'w', encoding="utf-8") as f:
                json.dump(self.__dict__, f, indent=4)
        except Exception:
            pass

CONFIG = AppConfig()
CONFIG.load()

class AppState:

    """Holds global application state."""
    def __init__(self):
        self.log_lines: list[str] = []
        self.is_running: bool = False       # True while a subprocess is active
        self.current_op: str  = ""          # Description of the running operation
        self.log_file: str    = ""          # Path to the current log file
        self.active_proc: subprocess.Popen = None # The active subprocess handle
        self.lock = threading.Lock()

    def append_log(self, line: str):
        with self.lock:
            self.log_lines.append(line)

    def clear_log(self):
        with self.lock:
            self.log_lines.clear()

    def get_log(self) -> list[str]:
        with self.lock:
            return list(self.log_lines)
            
    def kill_proc(self):
        with self.lock:
            if self.active_proc and self.active_proc.poll() is None:
                self.active_proc.terminate()
                self.append_log("")
                self.append_log("⚠ Process terminated by user.")

STATE = AppState()

# ═══════════════════════════════════════════════════════════════════════════
# Utility Functions
# ═══════════════════════════════════════════════════════════════════════════

def safe_addstr(win, y: int, x: int, text: str, attr=0):
    """Write text to a curses window, silently ignoring out-of-bounds errors."""
    h, w = win.getmaxyx()
    if y < 0 or y >= h or x < 0:
        return
    # Truncate to fit the window width
    max_len = w - x - 1
    if max_len <= 0:
        return
    try:
        win.addnstr(y, x, text, max_len, attr)
    except curses.error:
        pass


def draw_header(stdscr):
    """Draw the top header bar with project name and status."""
    h, w = stdscr.getmaxyx()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    model_path = os.path.join(PROJECT_ROOT, "models", "finrlx_ppo.zip")
    if os.path.exists(model_path):
        mtime = datetime.fromtimestamp(os.path.getmtime(model_path)).strftime("%b %d %H:%M")
        size_mb = os.path.getsize(model_path) / (1024*1024)
        model_status = f"PPO Model: OK ({size_mb:.1f}MB, {mtime})"
    else:
        model_status = "PPO Model: NOT FOUND"

    if STATE.is_running:
        frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        spin = frames[int(time.time() * 10) % len(frames)]
        task_str = f"{spin} {STATE.current_op}"
        max_str_len = max(5, w - len(model_status) - 38)
        if len(task_str) > max_str_len:
            task_str = task_str[:max_str_len] + "..."
        right_panel = f" {task_str} [Press L to view] "
    else:
        right_panel = f" {now}  "

    header = f"  AI STONKS V2 DASHBOARD  │  {model_status}  │ {right_panel}"
    header = header.ljust(w)

    safe_addstr(stdscr, 0, 0, header, curses.color_pair(COLOR_HEADER) | curses.A_BOLD)

    if STATE.is_running:
        prefix_len = len(f"  AI STONKS V2 DASHBOARD  │  {model_status}  │")
        safe_addstr(stdscr, 0, prefix_len, right_panel, curses.color_pair(COLOR_HIGHLIGHT) | curses.A_BOLD)


def draw_footer(stdscr, text: str = "Press the option key to select  │  q = Quit"):
    """Draw a footer bar with help text."""
    if STATE.is_running and " L =" not in text:
        text += "  │  L = Live Task"

    h, w = stdscr.getmaxyx()
    footer = f"  {text}  ".ljust(w)
    safe_addstr(stdscr, h - 1, 0, footer, curses.color_pair(COLOR_HEADER))


def wait_for_enter(stdscr):
    """Wait until the user presses ENTER, ESC, or 'q'."""
    while True:
        key = stdscr.getch()
        if key in (10, 13, 27, ord('q'), curses.KEY_ENTER):
            break


def text_input(stdscr, prompt: str, default: str = "", y: int = -1, x: int = 2) -> str:
    h, w = stdscr.getmaxyx()
    if y < 0:
        y = h // 2
    curses.echo()
    curses.curs_set(1)
    display = f"{prompt} [{default}]: "
    safe_addstr(stdscr, y, x, display, curses.color_pair(COLOR_INFO))
    stdscr.refresh()
    try:
        input_win = curses.newwin(1, w - x - len(display) - 2, y, x + len(display))
        input_win.refresh()
        raw = input_win.getstr(0, 0, 80).decode("utf-8").strip()
    except Exception:
        raw = ""
    curses.noecho()
    curses.curs_set(0)
    safe_addstr(stdscr, y, 0, " " * (w - 1))
    return raw if raw else default

def confirm_prompt(stdscr, message: str, y: int = -1) -> bool:
    """Show a Y/n confirmation prompt."""
    if CONFIG.auto_run:
        return True
    h, w = stdscr.getmaxyx()
    if y < 0:
        y = h // 2

    safe_addstr(stdscr, y, 2, f"{message} [Y/n]: ", curses.color_pair(COLOR_WARNING) | curses.A_BOLD)
    stdscr.refresh()

    while True:
        key = stdscr.getch()
        if key in (10, 13, curses.KEY_ENTER, ord('y'), ord('Y')):
            return True
        elif key in (27, ord('n'), ord('N')):
            return False
        elif key != -1:
            pass


# ═══════════════════════════════════════════════════════════════════════════
# Subprocess Runner (Background Thread)
# ═══════════════════════════════════════════════════════════════════════════

def run_subprocess(cmd: list[str], operation_name: str, env_overrides: dict = None):
    """
    Run a command as a subprocess, capturing stdout+stderr line-by-line
    into the global STATE log buffer.
    """
    STATE.clear_log()
    STATE.is_running = True
    STATE.current_op = operation_name
    STATE.log_file = SESSION_LOG

    STATE.append_log(f"═══ {operation_name} ═══")
    STATE.append_log(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    STATE.append_log(f"Command: {' '.join(cmd)}")
    STATE.append_log("─" * 50)
    STATE.append_log("")

    env = os.environ.copy()
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{current_pythonpath}" if current_pythonpath else PROJECT_ROOT
    env["PYTHONUTF8"] = "1"
    if env_overrides:
        env.update(env_overrides)

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=PROJECT_ROOT,
            env=env,
        )
        STATE.active_proc = proc

        with open(SESSION_LOG, "a", encoding="utf-8") as f:
            f.write(f"\n\n═══ {operation_name} ═══\n")
            f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Command: {' '.join(cmd)}\n")
            f.write("─" * 50 + "\n\n")

            for line in proc.stdout:
                clean = line.rstrip("\n")
                STATE.append_log(clean)
                f.write(line)
                f.flush()

            proc.wait()

        STATE.append_log("")
        STATE.append_log("─" * 50)
        exit_code = proc.returncode
        if exit_code == 0:
            STATE.append_log(f"✓ {operation_name} completed successfully (exit code 0)")
        elif exit_code == -15 or exit_code == 15 or exit_code == 1:
            # 15 is standard SIGTERM, -15 is Popen sign, 1 might be sys.exit from term
            STATE.append_log(f"⚠ {operation_name} stopped (exit code {exit_code})")
        else:
            STATE.append_log(f"✗ {operation_name} failed (exit code {exit_code})")
        STATE.append_log(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    except FileNotFoundError:
        STATE.append_log(f"✗ ERROR: Could not find executable: {cmd[0]}")
    except Exception as e:
        STATE.append_log(f"✗ ERROR: {e}")
    finally:
        STATE.is_running = False
        STATE.active_proc = None


def run_in_background(cmd: list[str], operation_name: str, env_overrides: dict = None):
    """Spawn run_subprocess in a daemon thread."""
    t = threading.Thread(
        target=run_subprocess,
        args=(cmd, operation_name, env_overrides),
        daemon=True
    )
    t.start()


# ═══════════════════════════════════════════════════════════════════════════
# Live Progress Display
# ═══════════════════════════════════════════════════════════════════════════

def show_live_output(stdscr):
    """
    Display a live-updating view of the subprocess output.
    Auto-scrolls to bottom.
    """
    stdscr.nodelay(True)
    spinner_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    frame = 0
    scroll_offset = 0
    auto_scroll = True

    while True:
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        draw_header(stdscr)

        # Title bar
        if STATE.is_running:
            spin = spinner_frames[frame % len(spinner_frames)]
            title = f" {spin} {STATE.current_op} — Running... (q = background, k = stop) "
            safe_addstr(stdscr, 2, 2, title, curses.color_pair(COLOR_WARNING) | curses.A_BOLD)
        else:
            safe_addstr(stdscr, 2, 2, f" ✓ {STATE.current_op} — Complete (press any key to return) ",
                        curses.color_pair(COLOR_SUCCESS) | curses.A_BOLD)

        # Log content area
        lines = STATE.get_log()
        content_start = 4
        content_height = h - content_start - 2

        if content_height < 1:
            stdscr.refresh()
            time.sleep(0.1)
            continue

        if auto_scroll:
            scroll_offset = max(0, len(lines) - content_height)

        visible = lines[scroll_offset:scroll_offset + content_height]
        for i, line in enumerate(visible):
            y = content_start + i
            if "✓" in line or "PASS" in line or "[PASS]" in line:
                attr = curses.color_pair(COLOR_SUCCESS)
            elif "✗" in line or "ERROR" in line or "[FAIL]" in line:
                attr = curses.color_pair(COLOR_ERROR) | curses.A_BOLD
            elif "⚠" in line or "WARN" in line:
                attr = curses.color_pair(COLOR_WARNING)
            elif line.startswith("═") or line.startswith("─") or line.startswith("┌") or line.startswith("└"):
                attr = curses.color_pair(COLOR_ACCENT)
            elif "Started:" in line or "Finished:" in line:
                attr = curses.color_pair(COLOR_INFO)
            else:
                attr = curses.color_pair(COLOR_DIM)
            safe_addstr(stdscr, y, 2, line, attr)

        # Scrollbar indicator
        total = len(lines)
        if total > content_height:
            pct = (scroll_offset + content_height) / total * 100
            safe_addstr(stdscr, h - 2, w - 20, f"Lines: {total}  {pct:.0f}%",
                        curses.color_pair(COLOR_DIM))

        footer_text = "↑/↓ = Scroll  │  HOME = Top  │  END = Bottom  │  q/ESC = Back to menu"
        if STATE.is_running:
            footer_text += "  │  k = Kill task"
        draw_footer(stdscr, footer_text)
        stdscr.refresh()

        try:
            key = stdscr.getch()
        except Exception:
            key = -1

        if key == ord('q') or key == 27:
            break
        elif key == ord('k') or key == ord('K'):
            if STATE.is_running:
                STATE.kill_proc()
        elif key == curses.KEY_UP:
            auto_scroll = False
            scroll_offset = max(0, scroll_offset - 1)
        elif key == curses.KEY_DOWN:
            auto_scroll = False
            scroll_offset = min(max(0, len(lines) - content_height), scroll_offset + 1)
        elif key == curses.KEY_PPAGE:
            auto_scroll = False
            scroll_offset = max(0, scroll_offset - content_height)
        elif key == curses.KEY_NPAGE:
            auto_scroll = False
            scroll_offset = min(max(0, len(lines) - content_height), scroll_offset + content_height)
        elif key == curses.KEY_HOME:
            auto_scroll = False
            scroll_offset = 0
        elif key == curses.KEY_END:
            auto_scroll = True
        elif key != -1 and not STATE.is_running:
            break

        frame += 1
        time.sleep(0.08)

    stdscr.nodelay(False)


# ═══════════════════════════════════════════════════════════════════════════
# Actions
# ═══════════════════════════════════════════════════════════════════════════

def action_auto_train(stdscr):
    """[1] Run Auto-Training Pipeline."""
    stdscr.erase()
    draw_header(stdscr)
    safe_addstr(stdscr, 3, 2, "RUN FINRL-X AUTO-TRAIN", curses.color_pair(COLOR_ACCENT) | curses.A_BOLD)
    safe_addstr(stdscr, 5, 2, "This runs the 4-phase training loop natively:", curses.color_pair(COLOR_DIM))
    safe_addstr(stdscr, 6, 4, "1. Automated Testing", curses.color_pair(COLOR_INFO))
    safe_addstr(stdscr, 7, 4, "2. Data Update Loop (prices & news via vector DB)", curses.color_pair(COLOR_INFO))
    safe_addstr(stdscr, 8, 4, "3. Retraining Phase (SB3 PPO fine-tuning)", curses.color_pair(COLOR_INFO))
    safe_addstr(stdscr, 9, 4, "4. Walk-Forward Stress Test Evaluation", curses.color_pair(COLOR_INFO))
    
    if not confirm_prompt(stdscr, "Start full automated training loop?", y=11):
        return
    elif CONFIG.auto_run:
        safe_addstr(stdscr, 11, 2, "Auto-running...", curses.color_pair(COLOR_WARNING))
        stdscr.refresh()
        time.sleep(0.5)

    cmd = [VENV_PYTHON, os.path.join(PROJECT_ROOT, "auto_train_loop.py")]
    env_vars = {
        "TRAINING_STEPS": str(CONFIG.rl_train_steps),
        "FINE_TUNE_STEPS": str(CONFIG.rl_fine_tune_steps)
    }
    run_in_background(cmd, "FinRL-X Training Pipeline", env_overrides=env_vars)

    show_live_output(stdscr)

def action_paper_trading(stdscr):
    """[2] Start Paper Trading Simulation."""
    stdscr.erase()
    draw_header(stdscr)
    safe_addstr(stdscr, 3, 2, "PAPER TRADING SIMULATION", curses.color_pair(COLOR_ACCENT) | curses.A_BOLD)
    safe_addstr(stdscr, 5, 2, "Connects to Alpaca to generate live trade orders based on model & sentiment.", curses.color_pair(COLOR_DIM))
    safe_addstr(stdscr, 6, 2, "Trades are permanently logged to 'logs/agent_diary.csv'.", curses.color_pair(COLOR_DIM))

    if not confirm_prompt(stdscr, "Launch simulated trading node?", y=8):
        return
    elif CONFIG.auto_run:
        safe_addstr(stdscr, 8, 2, "Auto-running...", curses.color_pair(COLOR_WARNING))
        stdscr.refresh()
        time.sleep(0.5)

    cmd = [VENV_PYTHON, os.path.join(PROJECT_ROOT, "paper_trading_sim.py"), str(CONFIG.pt_hours), str(CONFIG.pt_interval)]
    run_in_background(cmd, f"Paper Trading Sim ({CONFIG.pt_hours}h, {CONFIG.pt_interval}s)")

    show_live_output(stdscr)

def action_mcp_server(stdscr):
    """[3] Start MCP Server."""
    stdscr.erase()
    draw_header(stdscr)
    safe_addstr(stdscr, 3, 2, "MCP SERVER (Model Context Protocol)", curses.color_pair(COLOR_ACCENT) | curses.A_BOLD)
    safe_addstr(stdscr, 5, 2, "Starts the FastMCP instance which provides external LLMs access to:", curses.color_pair(COLOR_DIM))
    safe_addstr(stdscr, 6, 4, "- trigger_simulated_training()", curses.color_pair(COLOR_INFO))
    safe_addstr(stdscr, 7, 4, "- evaluate_drawdown()", curses.color_pair(COLOR_INFO))
    safe_addstr(stdscr, 8, 4, "- agent_diary.csv & hybrid_data.csv (Resources)", curses.color_pair(COLOR_INFO))

    if not confirm_prompt(stdscr, "Start MCP Server?", y=10):
        return

    cmd = [VENV_PYTHON, os.path.join(PROJECT_ROOT, "mcp_server.py")]
    run_in_background(cmd, "MCP Server (FastMCP stdio)")
    show_live_output(stdscr)

def action_terminal_dashboard(stdscr):
    """[4] Open Terminal Telemetry Dashboard (Foreground)."""
    stdscr.erase()
    draw_header(stdscr)
    safe_addstr(stdscr, 3, 2, "TERMINAL TELEMETRY DASHBOARD", curses.color_pair(COLOR_ACCENT) | curses.A_BOLD)
    safe_addstr(stdscr, 5, 2, "This will launch the 4-quadrant Textual streaming UI.", curses.color_pair(COLOR_DIM))
    safe_addstr(stdscr, 6, 2, "The main menu will be suspended until you exit the telemetry UI (press 'q').", curses.color_pair(COLOR_WARNING))

    if not confirm_prompt(stdscr, "Open live telemetry dashboard?", y=8):
        return
        
    # We must suspend curses, hand over control to textual, then resume curses
    curses.endwin()
    try:
        subprocess.run([VENV_PYTHON, os.path.join(PROJECT_ROOT, "terminal_dashboard.py")])
    except Exception as e:
        print(f"Error launching terminal dashboard: {e}")
        time.sleep(2)
    finally:
        # Refresh the main menu terminal
        stdscr.refresh()

def action_system_diagnostics(stdscr):
    """[5] Run System Diagnostics."""
    stdscr.erase()
    draw_header(stdscr)
    safe_addstr(stdscr, 3, 2, "SYSTEM DIAGNOSTICS & API CHECK", curses.color_pair(COLOR_ACCENT) | curses.A_BOLD)
    safe_addstr(stdscr, 5, 2, "We will run a series of environment, API, and database checks.", curses.color_pair(COLOR_DIM))

    if not confirm_prompt(stdscr, "Run diagnostics?", y=7):
        return

    # Use inline script to verify APIs (using the exact environment as the dashboard)
    script = """
import os, sys, time, json
from dotenv import load_dotenv

def check_env():
    load_dotenv()
    print("═" * 40)
    print(" [1] ENVIRONMENT CHECK")
    print("═" * 40)
    keys = ["OPENROUTER_API_KEY", "ALPACA_API_KEY", "ALPACA_SECRET_KEY", "REDIS_URL", "TRAINING_TICKERS"]
    for k in keys:
        if os.getenv(k):
            print(f"  ✓ {k} is SET")
        else:
            print(f"  ✗ {k} is MISSING")

def check_redis():
    print("\\n" + "═" * 40)
    print(" [2] REDIS DATABASE")
    print("═" * 40)
    try:
        import redis
        url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        r = redis.from_url(url, socket_connect_timeout=2)
        r.ping()
        print(f"  ✓ Connected to Redis at {url}")
    except Exception as e:
        print(f"  ✗ Redis connection failed: {e}")

def check_alpaca():
    print("\\n" + "═" * 40)
    print(" [3] ALPACA PAPER TRADING")
    print("═" * 40)
    try:
        from alpaca.trading.client import TradingClient
        key = os.getenv("ALPACA_API_KEY", "")
        secret = os.getenv("ALPACA_SECRET_KEY", "")
        if not key or not secret:
            print("  ⚠ Alpaca keys not found. Skipping.")
            return
        client = TradingClient(key, secret, paper=True)
        acc = client.get_account()
        print(f"  ✓ Connected to Alpaca. Core cash: ${float(acc.cash):.2f}")
    except Exception as e:
        print(f"  ✗ Alpaca connection failed: {e}")

def check_openrouter():
    print("\\n" + "═" * 40)
    print(" [4] OPENROUTER API (LLMs)")
    print("═" * 40)
    try:
        import requests
        key = os.getenv("OPENROUTER_API_KEY", "")
        if not key:
            print("  ⚠ OpenRouter key not found. Skipping.")
            return
        
        # Openrouter auth key check
        headers = {"Authorization": f"Bearer {key}"}
        res = requests.get("https://openrouter.ai/api/v1/auth/key", headers=headers, timeout=5)
        
        if res.status_code == 200:
            print(f"  ✓ Authenticated with OpenRouter. Limit info: {res.json().get('data', {}).get('rate_limit', 'Unknown')}")
        else:
            print(f"  ✗ OpenRouter API error: {res.status_code} {res.text}")
    except Exception as e:
        print(f"  ✗ OpenRouter API request failed: {e}")

if __name__ == "__main__":
    check_env()
    check_redis()
    check_alpaca()
    check_openrouter()
    print("\\nAll diagnostics complete.")
"""
    cmd = [VENV_PYTHON, "-c", script]
    run_in_background(cmd, "System Diagnostics & API Status")
    show_live_output(stdscr)



def action_configuration(stdscr):
    """[C] Persistent configuration menu to set testing defaults."""
    layout = [
        ("── General Preferences ──", None, None, ""),
        ("Skip Confirmations (Auto-run)", "auto_run", bool, "Turn on to bypass prompts"),
        ("", None, None, ""),
        ("── Auto-Training Loop parameters ──", None, None, ""),
        ("Training Timesteps", "rl_train_steps", str, "Steps for SB3 PPO initial training"),
        ("Fine-Tune Steps", "rl_fine_tune_steps", str, "Steps for phase 3 retraining"),
        ("", None, None, ""),
        ("── Paper Trading Sim ──", None, None, ""),
        ("Duration (hours)", "pt_hours", str, "How long to run the simulation"),
        ("Tick Interval (seconds)", "pt_interval", str, "Wait time between bars")
    ]

    selectable = [item for item in layout if item[1] is not None]
    selected = 0

    while True:
        stdscr.erase()
        draw_header(stdscr)
        h, w = stdscr.getmaxyx()
        safe_addstr(stdscr, 2, 2, "CONFIGURATION MENU", curses.color_pair(COLOR_ACCENT) | curses.A_BOLD)
        safe_addstr(stdscr, 3, 2, "These settings are saved automatically and used for runtime modes.", curses.color_pair(COLOR_DIM))

        row = 5
        sel_idx = 0
        for label, key, type_, desc in layout:
            if key is None:
                safe_addstr(stdscr, row, 2, label, curses.color_pair(COLOR_ACCENT))
            else:
                val = getattr(CONFIG, key)
                marker = "►" if sel_idx == selected else " "
                attr = curses.color_pair(COLOR_HIGHLIGHT) | curses.A_BOLD if sel_idx == selected else curses.color_pair(COLOR_INFO)

                display_val = ("Yes (True)" if val else "No (False)") if type_ == bool else str(val)
                safe_addstr(stdscr, row, 2, f"{marker} {label:<30} : {display_val}", attr)
                sel_idx += 1
            row += 1

        current_desc = selectable[selected][3]
        desc_text = f" Info: {current_desc} "
        safe_addstr(stdscr, h - 4, 2, desc_text.ljust(w - 4), curses.color_pair(COLOR_WARNING) | curses.A_BOLD)

        draw_footer(stdscr, "↑↓ = Navigate  │  ENTER = Edit / Toggle  │  q/ESC = Save & Return")
        stdscr.refresh()

        ch = stdscr.getch()
        if ch == ord('q') or ch == 27:
            CONFIG.save()
            break
        elif ch == curses.KEY_UP:
            selected = max(0, selected - 1)
        elif ch == curses.KEY_DOWN:
            selected = min(len(selectable) - 1, selected + 1)
        elif ch in (curses.KEY_ENTER, 10, 13):
            label, key, type_, desc = selectable[selected]
            if type_ == bool:
                setattr(CONFIG, key, not getattr(CONFIG, key))
            else:
                current_val = getattr(CONFIG, key)
                new_val = text_input(stdscr, f"New {label}", current_val, y=row + 1)
                if new_val is not None and new_val.strip() != "":
                    setattr(CONFIG, key, new_val.strip())
            CONFIG.save()

# ═══════════════════════════════════════════════════════════════════════════
# Menu UI
# ═══════════════════════════════════════════════════════════════════════════

def draw_menu(stdscr, active_idx: int):
    """Draw the main navigation menu."""
    stdscr.erase()
    draw_header(stdscr)
    h, w = stdscr.getmaxyx()

    # ASCII Title
    title = [
        r"   __ _       ___  _               _           __   _ ___ ",
        r"  / /(_)_ __ / _ \| |         ___ | |_ __  _  / /  | |__ \ ",
        r" / / | | '_// /_\/| |  ____  / __|| __/ _\| |/ / v2|_  / / ",
        r"/ /__| | | / /_\\ | | |____| \__ \| || (_)  / /_     / //_ ",
        r"\____/_|_| \____/ |_|        |___/ \__\__/  \____|  |_____|",
    ]

    title_y = 2
    for i, line in enumerate(title):
        safe_addstr(stdscr, title_y + i, 4, line, curses.color_pair(COLOR_TITLE) | curses.A_BOLD)

    # Menu Options
    options = [
        ("1", "Run Auto-Training Pipeline",      "Runs the 4-phase PPO training loop"),
        ("2", "Start Paper Trading Sim",         "Connects to Alpaca & Redis for live simulation"),
        ("3", "Start MCP Server",                "Runs the FastMCP node linking to Claude/Desktop context"),
                ("4", "Open Live Telemetry Dashboard",   "Foreground visualizer (Textual App)"),
        ("5", "Run System Diagnostics",          "Verifies DB & Alpaca/OpenRouter API credentials"),
        ("c", "Configuration Settings",          "Modify parameters & toggle auto-run"),
    ]

    menu_y = title_y + len(title) + 3
    for i, (key, name, desc) in enumerate(options):
        y = menu_y + (i * 2)
        if i == active_idx:
            safe_addstr(stdscr, y, 4, f" {key} ", curses.color_pair(COLOR_HIGHLIGHT) | curses.A_BOLD)
            safe_addstr(stdscr, y, 8, f" {name:<29}", curses.color_pair(COLOR_HIGHLIGHT) | curses.A_BOLD)
            safe_addstr(stdscr, y, 38, f" {desc}", curses.color_pair(COLOR_HIGHLIGHT))
        else:
            safe_addstr(stdscr, y, 4, f"[{key}]", curses.color_pair(COLOR_MENU) | curses.A_BOLD)
            safe_addstr(stdscr, y, 8, f" {name:<29}", curses.color_pair(COLOR_INFO))
            safe_addstr(stdscr, y, 38, f" {desc}", curses.color_pair(COLOR_DIM))

    instructions = "Use ↑/↓ keys to select, ENTER to confirm, or press a number key."
    safe_addstr(stdscr, menu_y + len(options)*2 + 2, 4, instructions, curses.color_pair(COLOR_DIM))

    if STATE.is_running:
        draw_footer(stdscr, "Wait for background process to finish before quitting.  │  L = Live Task")
    else:
        draw_footer(stdscr, "↑/↓ = Move  │  ENTER = Select  │  q = Quit")

    stdscr.refresh()


def main_loop(stdscr):
    # Hide cursor
    curses.curs_set(0)
    init_colors()

    active_idx = 0
    max_idx = 4

    stdscr.nodelay(True)

    while True:
        draw_menu(stdscr, active_idx)
        time.sleep(0.05)

        try:
            key = stdscr.getch()
        except Exception:
            key = -1

        if key == -1:
            continue

        if key == ord('q') or key == 27:
            if STATE.is_running:
                safe_addstr(stdscr, curses.LINES - 2, 2, "⚠ Background task exists! Stop it first with 'L' -> 'k'.", curses.color_pair(COLOR_ERROR) | curses.A_BOLD)
                stdscr.refresh()
                time.sleep(1.5)
            else:
                break
        elif key == curses.KEY_UP:
            active_idx = max(0, active_idx - 1)
        elif key == curses.KEY_DOWN:
            active_idx = min(max_idx, active_idx + 1)
        elif key in (10, 13, curses.KEY_ENTER):
            if active_idx == 0:
                action_auto_train(stdscr)
            elif active_idx == 1:
                action_paper_trading(stdscr)
            elif active_idx == 2:
                action_mcp_server(stdscr)
            elif active_idx == 3:
                action_terminal_dashboard(stdscr)
            elif active_idx == 4:
                action_system_diagnostics(stdscr)

        # Hotkeys
        elif key == ord('1'):
            action_auto_train(stdscr)
        elif key == ord('2'):
            action_paper_trading(stdscr)
        elif key == ord('3'):
            action_mcp_server(stdscr)
        elif key == ord('4'):
            action_terminal_dashboard(stdscr)
        elif key == ord('5'):
            action_system_diagnostics(stdscr)
        elif key == ord('c') or key == ord('C'):
            action_configuration(stdscr)

        elif key == ord('L') or key == ord('l'):
            if STATE.is_running:
                show_live_output(stdscr)


if __name__ == "__main__":
    try:
        curses.wrapper(main_loop)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Fatal UI error: {e}")
        time.sleep(2)
