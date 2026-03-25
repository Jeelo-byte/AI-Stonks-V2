import re

with open('dashboard.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Insert AppConfig
config_block = '''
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
'''
content = content.replace("class AppState:", config_block)

# 2. Add text_input function right after wait_for_enter
text_input_block = '''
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

def confirm_prompt
'''
content = content.replace("def confirm_prompt", text_input_block)

# 3. Modify confirm_prompt to check CONFIG.auto_run
auto_run_block = '''def confirm_prompt(stdscr, message: str, y: int = -1) -> bool:
    """Show a Y/n confirmation prompt."""
    if CONFIG.auto_run:
        return True
'''
content = re.sub(r'def confirm_prompt\(stdscr, message: str, y: int = -1\) -> bool:\s+"""Show a Y/n confirmation prompt."""', auto_run_block, content)

# 4. Modify action_auto_train
train_auto_block = '''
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
'''
# Using precise replacement for action_auto_train body ending
content = re.sub(
    r'    if not confirm_prompt.+?run_in_background.+?"FinRL-X Training Pipeline"\)',
    train_auto_block.strip() + '\n',
    content,
    flags=re.DOTALL
)

# 5. Modify action_paper_trading
pt_block = '''
    if not confirm_prompt(stdscr, "Launch simulated trading node?", y=8):
        return
    elif CONFIG.auto_run:
        safe_addstr(stdscr, 8, 2, "Auto-running...", curses.color_pair(COLOR_WARNING))
        stdscr.refresh()
        time.sleep(0.5)

    cmd = [VENV_PYTHON, os.path.join(PROJECT_ROOT, "paper_trading_sim.py"), str(CONFIG.pt_hours), str(CONFIG.pt_interval)]
    run_in_background(cmd, f"Paper Trading Sim ({CONFIG.pt_hours}h, {CONFIG.pt_interval}s)")
'''
content = re.sub(
    r'    if not confirm_prompt.+?run_in_background.+?"Paper Trading Sim \(8h, 60s\)"\)',
    pt_block.strip() + '\n',
    content,
    flags=re.DOTALL
)

# 6. Add action_configuration
config_action = '''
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
'''
content = content.replace("# ═══════════════════════════════════════════════════════════════════════════\n# Menu UI", config_action + "# Menu UI")

# 7. Menu UI update
menu_opt_block = r'''        ("4", "Open Live Telemetry Dashboard",   "Foreground visualizer (Textual App)"),
        ("5", "Run System Diagnostics",          "Verifies DB & Alpaca/OpenRouter API credentials"),
        ("c", "Configuration Settings",          "Modify parameters & toggle auto-run"),'''
content = re.sub(r'\("4",.+?\),\n\s+\("5",.+?\),', menu_opt_block, content, flags=re.DOTALL)

# 8. Main Loop events
loop_events = '''
        elif key == ord('5'):
            action_system_diagnostics(stdscr)
        elif key == ord('c') or key == ord('C'):
            action_configuration(stdscr)
'''
content = content.replace("elif key == ord('5'):\n            action_system_diagnostics(stdscr)", loop_events.strip())

with open('dashboard.py', 'w', encoding='utf-8') as f:
    f.write(content)
print("Dashboard successfully patched!")
