import time
import sys
import os
import msvcrt
import threading
from datetime import datetime, timezone
import httpx
from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.live import Live
from rich import box

# Ensure project root in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.database import (
    init_db,
    record_generation_event,
    get_today_stats,
    get_lifetime_stats,
    get_recent_events,
    get_setting,
    set_setting
)

class LlamaTuiTracker:
    def __init__(self, server_url: str = "http://127.0.0.1:8081", poll_interval: float = 0.5):
        self.server_url = server_url.rstrip("/")
        self.poll_interval = poll_interval
        self.console = Console()
        
        # State
        self.running = True
        self.is_connected = False
        self.model_name = "Detecting..."
        self.last_error = "Waiting for connection..."
        
        # Telemetry
        self.current_tok_per_sec = 0.0
        self.current_prompt_speed_tps = 0.0
        self.active_slots = []
        self.total_slots = 1
        
        # Session counters
        self.session_prompt = 0
        self.session_completion = 0
        
        # Internal slot tracking for completions
        self._prev_slots = {}
        self._seen_completed_tasks = set()
        self._slot_gen_starts = {}
        
        # Simulation mode toggle
        self.simulation_mode = False
        self._sim_task_id = 100
        self._sim_state = {"is_processing": False, "prompt": 0, "decoded": 0, "target": 0, "speed": 35.0, "t_start": 0}
        
        # Pricing config (per 1M tokens)
        self.input_cost_per_m = float(get_setting("cost_input_per_m", "3.00"))
        self.output_cost_per_m = float(get_setting("cost_output_per_m", "15.00"))
        self.comparison_model = get_setting("comparison_model", "Claude 3.5 Sonnet")
        
        # Message log for transient notifications
        self.status_msg = "Ready. Press [S] for Simulator, [R] to Reset Session, [Q] to Quit."

    def calculate_savings(self, prompt_tokens: int, completion_tokens: int) -> float:
        in_cost = (prompt_tokens / 1_000_000.0) * self.input_cost_per_m
        out_cost = (completion_tokens / 1_000_000.0) * self.output_cost_per_m
        return in_cost + out_cost

    def poll_server(self):
        if self.simulation_mode:
            self._step_simulation()
            return

        try:
            with httpx.Client(timeout=1.2) as client:
                # 1. Fetch model info from /v1/models or /props
                if self.model_name in ("Detecting...", "Unknown Model", "llama.cpp", ""):
                    try:
                        m_resp = client.get(f"{self.server_url}/v1/models")
                        if m_resp.status_code == 200:
                            m_data = m_resp.json()
                            if "data" in m_data and len(m_data["data"]) > 0:
                                self.model_name = m_data["data"][0].get("id", "llama.cpp")
                    except Exception:
                        pass
                        
                    if self.model_name in ("Detecting...", "Unknown Model", ""):
                        try:
                            p_resp = client.get(f"{self.server_url}/props")
                            if p_resp.status_code == 200:
                                props = p_resp.json()
                                self.total_slots = props.get("total_slots", self.total_slots)
                                self.model_name = props.get("model_alias", props.get("model", "llama.cpp"))
                        except Exception:
                            pass
                
                # 2. Fetch slots
                s_resp = client.get(f"{self.server_url}/slots")
                if s_resp.status_code == 200:
                    self.is_connected = True
                    self.last_error = ""
                    self._process_slots(s_resp.json())
                else:
                    self.is_connected = False
                    self.last_error = f"HTTP {s_resp.status_code}"
                    self.current_tok_per_sec = 0.0
                    self.current_prompt_speed_tps = 0.0
        except httpx.ConnectError:
            self.is_connected = False
            self.last_error = f"Cannot reach {self.server_url}"
            self.current_tok_per_sec = 0.0
            self.current_prompt_speed_tps = 0.0
            self.active_slots = []
        except Exception as e:
            self.is_connected = False
            self.last_error = str(e)
            self.current_tok_per_sec = 0.0
            self.current_prompt_speed_tps = 0.0

    def _process_slots(self, slots_data):
        now = time.time()
        total_live_tps = 0.0
        total_prompt_tps = 0.0
        parsed = []
        
        for slot in slots_data:
            slot_id = slot.get("id", 0)
            id_task = slot.get("id_task")
            is_processing = slot.get("is_processing", False)
            n_ctx = slot.get("n_ctx", 4096)
            
            # Robust next_token parsing
            next_tok = slot.get("next_token")
            if isinstance(next_tok, list) and len(next_tok) > 0:
                nt = next_tok[0] if isinstance(next_tok[0], dict) else {}
            elif isinstance(next_tok, dict):
                nt = next_tok
            else:
                nt = {}
                
            n_decoded = nt.get("n_decoded", slot.get("n_decoded", 0))
            has_next = nt.get("has_next_token", slot.get("has_next_token", False))
            n_remain = nt.get("n_remain", -1)
            
            # Prompt tokens
            n_prompt = slot.get("n_prompt_tokens", slot.get("n_prompt_tokens_processed", 0))
            if n_prompt == 0:
                n_prompt = slot.get("n_prompt_tokens_processed", 0)
            
            # Timestamps
            t_start_gen = slot.get("t_start_generation", 0.0)
            t_start_proc = slot.get("t_start_processing", 0.0)
            
            # Determine state
            state = "IDLE"
            slot_tps = 0.0
            slot_prompt_tps = 0.0
            
            if is_processing or has_next:
                if n_decoded > 0:
                    state = "GENERATING"
                    if slot_id not in self._slot_gen_starts:
                        self._slot_gen_starts[slot_id] = t_start_gen if t_start_gen > 0 else now
                    elapsed = max(0.001, now - self._slot_gen_starts[slot_id])
                    slot_tps = n_decoded / elapsed
                    total_live_tps += slot_tps
                elif n_prompt > 0:
                    state = "PROMPT"
                    if t_start_proc > 0:
                        elapsed_p = max(0.001, (t_start_gen or now) - t_start_proc)
                        slot_prompt_tps = n_prompt / elapsed_p
                        total_prompt_tps += slot_prompt_tps
            else:
                # Slot is not actively processing
                if slot_id in self._slot_gen_starts:
                    del self._slot_gen_starts[slot_id]
            
            ctx_pct = min(100.0, ((n_prompt + n_decoded) / max(1, n_ctx)) * 100)
            
            slot_info = {
                "slot_id": slot_id,
                "id_task": id_task,
                "state": state,
                "is_processing": is_processing,
                "has_next": has_next,
                "n_ctx": n_ctx,
                "n_prompt": n_prompt,
                "n_decoded": n_decoded,
                "n_remain": n_remain,
                "context_usage_percent": ctx_pct,
                "current_speed_tps": slot_tps,
                "prompt_speed_tps": slot_prompt_tps,
                "elapsed_gen": (now - self._slot_gen_starts.get(slot_id, now)) if state == "GENERATING" else 1.0
            }
            parsed.append(slot_info)
            
            # Task completion detection
            prev = self._prev_slots.get(slot_id)
            if prev:
                prev_task = prev.get("id_task")
                prev_proc = prev.get("is_processing") or prev.get("has_next")
                prev_decoded = prev.get("n_decoded", 0)
                prev_prompt = prev.get("n_prompt", 0)
                
                # Check if task finished or transitioned
                if prev_proc and (not is_processing and not has_next):
                    if prev_task and prev_task not in self._seen_completed_tasks:
                        self._seen_completed_tasks.add(prev_task)
                        comp_toks = max(n_decoded, prev_decoded)
                        prompt_toks = max(n_prompt, prev_prompt)
                        if comp_toks > 0 or prompt_toks > 0:
                            dur = max(0.1, prev.get("elapsed_gen", 1.0))
                            speed = prev.get("current_speed_tps", 0.0)
                            record_generation_event(
                                prompt_tokens=prompt_toks,
                                completion_tokens=comp_toks,
                                duration_sec=round(dur, 2),
                                slot_id=slot_id,
                                task_id=prev_task if isinstance(prev_task, int) else 0,
                                completion_speed_tps=round(speed, 2),
                                model_name=self.model_name
                            )
                            self.session_prompt += prompt_toks
                            self.session_completion += comp_toks
                            self.status_msg = f"Task #{prev_task} finished ({prompt_toks} in, {comp_toks} out @ {speed:.1f} tps)"
            
            self._prev_slots[slot_id] = slot_info
            
        self.active_slots = parsed
        self.total_slots = len(parsed) or self.total_slots
        self.current_tok_per_sec = total_live_tps
        self.current_prompt_speed_tps = total_prompt_tps

    def _step_simulation(self):
        import random
        self.is_connected = True
        self.last_error = ""
        self.model_name = "Qwen2.5-7B (Simulated)"
        sim = self._sim_state
        now = time.time()
        
        if not sim["is_processing"]:
            if random.random() < 0.4:
                self._sim_task_id += 1
                sim["is_processing"] = True
                sim["prompt"] = random.randint(150, 600)
                sim["target"] = random.randint(80, 350)
                sim["decoded"] = 0
                sim["t_start"] = now
                sim["speed"] = random.uniform(32.0, 54.0)
                self.current_prompt_speed_tps = random.uniform(250.0, 550.0)
            else:
                self.current_tok_per_sec = 0.0
                self.current_prompt_speed_tps = 0.0
                self.active_slots = [{
                    "slot_id": 0, "id_task": 0, "state": "IDLE", "is_processing": False,
                    "n_ctx": 8192, "n_prompt": 0, "n_decoded": 0, "context_usage_percent": 0.0,
                    "current_speed_tps": 0.0
                }]
                return
        
        # Step progress
        sim["decoded"] += int(sim["speed"] * self.poll_interval) + random.randint(-1, 2)
        sim["decoded"] = max(1, sim["decoded"])
        self.current_tok_per_sec = sim["speed"] + random.uniform(-2.0, 2.0)
        
        ctx_pct = min(100.0, ((sim["prompt"] + sim["decoded"]) / 8192) * 100)
        self.active_slots = [{
            "slot_id": 0,
            "id_task": self._sim_task_id,
            "state": "GENERATING",
            "is_processing": True,
            "n_ctx": 8192,
            "n_prompt": sim["prompt"],
            "n_decoded": sim["decoded"],
            "context_usage_percent": ctx_pct,
            "current_speed_tps": self.current_tok_per_sec
        }]
        
        if sim["decoded"] >= sim["target"]:
            dur = max(0.5, now - sim["t_start"])
            record_generation_event(
                prompt_tokens=sim["prompt"],
                completion_tokens=sim["decoded"],
                duration_sec=round(dur, 2),
                slot_id=0,
                task_id=self._sim_task_id,
                completion_speed_tps=round(sim["speed"], 2),
                model_name=self.model_name
            )
            self.session_prompt += sim["prompt"]
            self.session_completion += sim["decoded"]
            sim["is_processing"] = False

    def handle_keyboard(self):
        """Non-blocking keyboard input check on Windows"""
        while self.running:
            if msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch in (b'q', b'Q', b'\x03'):
                    self.running = False
                    break
                elif ch in (b's', b'S'):
                    self.simulation_mode = not self.simulation_mode
                    state = "ENABLED" if self.simulation_mode else "DISABLED"
                    self.status_msg = f"Test Simulator {state}."
                elif ch in (b'r', b'R'):
                    self.session_prompt = 0
                    self.session_completion = 0
                    self.status_msg = "Session tokens reset to 0."
            time.sleep(0.05)

    def render_ui(self) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="metrics", size=7),
            Layout(name="middle", size=9),
            Layout(name="logs", size=8),
            Layout(name="footer", size=2)
        )
        
        # 1. Header
        status_text = Text()
        status_text.append(" LLAMA.CPP TOKEN TRACKER ", style="bold white on blue")
        status_text.append("  Target: ", style="dim")
        status_text.append(f"{self.server_url} ", style="bold")
        
        if self.is_connected:
            status_text.append("[ONLINE]", style="bold green")
        else:
            status_text.append("[OFFLINE - Retrying]", style="bold yellow")
            
        status_text.append("  Model: ", style="dim")
        status_text.append(f"{self.model_name}", style="cyan bold")
        
        if self.simulation_mode:
            status_text.append("  [SIMULATION ACTIVE]", style="bold magenta")
            
        layout["header"].update(Panel(status_text, box=box.ROUNDED, style="blue"))

        # 2. Key Metrics Grid
        today = get_today_stats()
        lifetime = get_lifetime_stats()
        
        metrics_table = Table.grid(expand=True)
        metrics_table.add_column(ratio=1)
        metrics_table.add_column(ratio=1)
        metrics_table.add_column(ratio=1)
        metrics_table.add_column(ratio=1)
        
        # Card 1: Speed
        speed_bar = self._make_progress_bar(self.current_tok_per_sec, 80.0, 15)
        p1 = Panel(
            f"[bold green]{self.current_tok_per_sec:5.1f}[/bold green] tok/s\n"
            f"{speed_bar}\n"
            f"[dim]Prompt: {self.current_prompt_speed_tps:.1f} tok/s[/dim]",
            title="[bold]⚡ LIVE SPEED[/bold]",
            box=box.ROUNDED
        )
        
        # Card 2: Today's Tokens
        today_total = today.get("total_tokens", 0)
        today_prompt = today.get("prompt_tokens", 0)
        today_comp = today.get("completion_tokens", 0)
        p2 = Panel(
            f"[bold white]{today_total:,}[/bold white] tok [dim]({today.get('total_requests', 0)} req)[/dim]\n"
            f"[cyan]In:[/cyan]  {today_prompt:,}\n"
            f"[green]Out:[/green] {today_comp:,}",
            title="[bold]📅 TODAY'S TOKENS[/bold]",
            box=box.ROUNDED
        )
        
        # Card 3: Current Session
        sess_total = self.session_prompt + self.session_completion
        p3 = Panel(
            f"[bold white]{sess_total:,}[/bold white] tok\n"
            f"[cyan]In:[/cyan]  {self.session_prompt:,}\n"
            f"[green]Out:[/green] {self.session_completion:,}",
            title="[bold]⏱️ CURRENT SESSION[/bold]",
            box=box.ROUNDED
        )
        
        # Card 4: Value Saved
        lifetime_total = lifetime.get("total_tokens", 0)
        savings = self.calculate_savings(lifetime.get("prompt_tokens", 0), lifetime.get("completion_tokens", 0))
        p4 = Panel(
            f"[bold green]${savings:,.2f}[/bold green] saved\n"
            f"[dim]vs {self.comparison_model}[/dim]\n"
            f"[dim]Lifetime: {lifetime_total:,} tok[/dim]",
            title="[bold]💰 VALUE SAVED[/bold]",
            box=box.ROUNDED
        )
        
        metrics_table.add_row(p1, p2, p3, p4)
        layout["metrics"].update(metrics_table)

        # 3. Middle Section: Slots Monitor
        slots_table = Table(box=box.SIMPLE_HEAD, expand=True, show_header=True)
        slots_table.add_column("Slot", style="bold", width=8)
        slots_table.add_column("State", width=14)
        slots_table.add_column("Task ID", width=10)
        slots_table.add_column("Prompt Tokens", justify="right")
        slots_table.add_column("Decoded Tokens", justify="right")
        slots_table.add_column("Speed (tok/s)", justify="right")
        slots_table.add_column("Context Window (KV Cache)", ratio=1)

        if not self.active_slots:
            slots_table.add_row("Slot #0", "[dim]IDLE[/dim]", "-", "0", "0", "0.0", "[dim]░░░░░░░░░░░░░░░░ 0% (0 / 4096)[/dim]")
        else:
            for s in self.active_slots:
                state_text = "[dim]IDLE[/dim]"
                if s.get("state") == "GENERATING":
                    state_text = "[bold green]GENERATING[/bold green]"
                elif s.get("state") == "PROMPT":
                    state_text = "[bold cyan]PROMPT PROC[/bold cyan]"
                
                pct = s.get("context_usage_percent", 0.0)
                n_ctx = s.get("n_ctx", 4096)
                used = s.get("n_prompt", 0) + s.get("n_decoded", 0)
                bar = self._make_progress_bar(pct, 100.0, 16)
                
                slots_table.add_row(
                    f"Slot #{s.get('slot_id', 0)}",
                    state_text,
                    f"#{s.get('id_task')}" if s.get('id_task') is not None else "-",
                    f"[cyan]{s.get('n_prompt', 0):,}[/cyan]",
                    f"[green]{s.get('n_decoded', 0):,}[/green]",
                    f"{s.get('current_speed_tps', 0.0):.1f}",
                    f"{bar} {pct:.1f}% ({used:,}/{n_ctx:,})"
                )

        layout["middle"].update(Panel(slots_table, title="[bold]🎛️ ACTIVE PROCESSING SLOTS[/bold]", box=box.ROUNDED))

        # 4. Recent Logs Table
        events = get_recent_events(limit=4)
        logs_table = Table(box=box.SIMPLE_HEAD, expand=True, show_header=True)
        logs_table.add_column("Time", width=10)
        logs_table.add_column("Slot", width=8)
        logs_table.add_column("Task ID", width=10)
        logs_table.add_column("Prompt In", justify="right")
        logs_table.add_column("Generated Out", justify="right")
        logs_table.add_column("Total", justify="right")
        logs_table.add_column("Duration", justify="right")
        logs_table.add_column("Speed (tok/s)", justify="right")

        if not events:
            logs_table.add_row("-", "-", "-", "-", "-", "-", "-", "[dim]No generation logs yet[/dim]")
        else:
            for ev in events:
                dt_str = ev.get("timestamp", "").split("T")[-1][:8]
                logs_table.add_row(
                    dt_str,
                    f"Slot #{ev.get('slot_id', 0)}",
                    f"#{ev.get('task_id', 0)}",
                    f"[cyan]{ev.get('prompt_tokens', 0):,}[/cyan]",
                    f"[green]{ev.get('completion_tokens', 0):,}[/green]",
                    f"[bold white]{ev.get('total_tokens', 0):,}[/bold white]",
                    f"{ev.get('duration_sec', 0.0):.2f}s",
                    f"[bold green]{ev.get('completion_speed_tps', 0.0):.1f}[/bold green]"
                )

        layout["logs"].update(Panel(logs_table, title="[bold]📋 RECENT GENERATION LOGS[/bold]", box=box.ROUNDED))

        # 5. Footer / Status Line
        footer_text = Text()
        footer_text.append(" HOTKEYS: ", style="bold yellow")
        footer_text.append("[S] ", style="bold white")
        footer_text.append("Toggle Simulator  ", style="dim")
        footer_text.append("[R] ", style="bold white")
        footer_text.append("Reset Session  ", style="dim")
        footer_text.append("[Q] ", style="bold white")
        footer_text.append("Quit  │  ", style="dim")
        footer_text.append(self.status_msg, style="italic")
        layout["footer"].update(footer_text)

        return layout

    def _make_progress_bar(self, val: float, max_val: float, width: int = 15) -> str:
        pct = max(0.0, min(1.0, val / max(1.0, max_val)))
        filled = int(round(pct * width))
        unfilled = width - filled
        return f"[green]{'█' * filled}[/green][dim]{'░' * unfilled}[/dim]"

    def run(self):
        init_db()
        # Start background keyboard thread
        kb_thread = threading.Thread(target=self.handle_keyboard, daemon=True)
        kb_thread.start()
        
        with Live(self.render_ui(), console=self.console, refresh_per_second=4, screen=True) as live:
            while self.running:
                self.poll_server()
                live.update(self.render_ui())
                time.sleep(self.poll_interval)
                
        self.console.print("\n[bold green]Tracker closed cleanly. Happy prompting![/bold green]\n")

if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8081"
    tracker = LlamaTuiTracker(server_url=url)
    tracker.run()
