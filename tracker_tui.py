import time
import sys
import os
import msvcrt
import threading
from datetime import datetime, timezone
from typing import Dict, Any, List, Set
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
    def __init__(self, server_url: str = "http://127.0.0.1:8081", poll_interval: float = 0.4):
        self.server_url = server_url.rstrip("/")
        self.poll_interval = poll_interval
        self.console = Console()
        
        # State
        self.running = True
        self.is_connected = False
        self.model_name = "Detecting..."
        self.last_error = "Connecting..."
        
        # Live Telemetry
        self.current_tok_per_sec = 0.0
        self.current_prompt_speed_tps = 0.0
        self.active_slots: List[Dict[str, Any]] = []
        self.total_slots = 1
        
        # Real-time session token counters
        self.session_prompt = 0
        self.session_completion = 0
        
        # Tracking internal state per slot across poll ticks
        # Map: slot_id -> {
        #   "task_id": int/None,
        #   "prev_decoded": int,
        #   "max_decoded": int,
        #   "prompt_tokens": int,
        #   "start_time": float,
        #   "tps_samples": list,
        #   "is_active": bool
        # }
        self._slot_trackers: Dict[int, Dict[str, Any]] = {}
        self._prev_poll_time = time.time()
        self._seen_completed_tasks: Set[Any] = set()
        
        # Simulation mode
        self.simulation_mode = False
        self._sim_task_id = 100
        self._sim_state = {
            "is_processing": False,
            "prompt": 0,
            "decoded": 0,
            "target": 0,
            "speed": 35.0,
            "t_start": 0.0
        }
        
        # Pricing config (Claude Opus 4.6 baseline: $15 input / $75 output per 1M)
        self.input_cost_per_m = float(get_setting("cost_input_per_m", "15.00"))
        self.output_cost_per_m = float(get_setting("cost_output_per_m", "75.00"))
        self.comparison_model = get_setting("comparison_model", "Claude Opus 4.6")
        
        # Status line message
        self.status_msg = "Ready. Press [S] for Simulator, [R] to Reset Session, [Q] to Quit."

    def calculate_savings(self, prompt_tokens: int, completion_tokens: int) -> float:
        in_cost = (prompt_tokens / 1_000_000.0) * self.input_cost_per_m
        out_cost = (completion_tokens / 1_000_000.0) * self.output_cost_per_m
        return in_cost + out_cost

    def poll_server(self):
        if self.simulation_mode:
            self._step_simulation()
            return

        now = time.time()
        dt = max(0.001, now - self._prev_poll_time)
        self._prev_poll_time = now

        try:
            with httpx.Client(timeout=1.0) as client:
                # 1. Detect Model Name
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
                
                # 2. Fetch Slots
                s_resp = client.get(f"{self.server_url}/slots")
                if s_resp.status_code == 200:
                    self.is_connected = True
                    self.last_error = ""
                    self._process_slots(s_resp.json(), now, dt)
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

    def _process_slots(self, slots_data: List[Dict[str, Any]], now: float, dt: float):
        total_live_tps = 0.0
        total_prompt_tps = 0.0
        parsed = []
        
        for slot in slots_data:
            slot_id = slot.get("id", 0)
            id_task = slot.get("id_task")
            is_processing = slot.get("is_processing", False)
            n_ctx = slot.get("n_ctx", 131072)
            
            # Robust parsing of next_token
            next_tok = slot.get("next_token")
            if isinstance(next_tok, list) and len(next_tok) > 0:
                nt = next_tok[0] if isinstance(next_tok[0], dict) else {}
            elif isinstance(next_tok, dict):
                nt = next_tok
            else:
                nt = {}
                
            n_decoded = nt.get("n_decoded", slot.get("n_decoded", 0))
            has_next = nt.get("has_next_token", slot.get("has_next_token", False))
            
            # Total context tokens in KV cache
            n_total_kv = slot.get("n_prompt_tokens", 0)
            n_prompt_proc = slot.get("n_prompt_tokens_processed", 0)
            
            # Retrieve or initialize slot state tracker
            if slot_id not in self._slot_trackers:
                self._slot_trackers[slot_id] = {
                    "task_id": id_task,
                    "prev_decoded": n_decoded,
                    "max_decoded": n_decoded,
                    "prompt_tokens": max(0, n_total_kv - n_decoded),
                    "start_time": now,
                    "tps_samples": [],
                    "is_active": (is_processing or has_next)
                }
                # If first time seeing an already idle task, mark as seen
                if not (is_processing or has_next) and id_task is not None:
                    self._seen_completed_tasks.add(id_task)
            
            st = self._slot_trackers[slot_id]
            is_currently_active = (is_processing or has_next or (n_decoded > 0 and id_task is not None))
            
            # Delta token calculation
            delta_decoded = 0
            slot_tps = 0.0
            
            # Check if new task started on this slot
            if id_task != st["task_id"] and id_task is not None:
                # Previous task finished if it was active
                if st["is_active"] and st["task_id"] and st["task_id"] not in self._seen_completed_tasks:
                    self._log_completed_task(slot_id, st, now)
                
                # Start tracking new task
                initial_prompt = max(0, n_total_kv - n_decoded) if n_total_kv > 0 else n_prompt_proc
                self.session_prompt += initial_prompt
                st["task_id"] = id_task
                st["prev_decoded"] = 0
                st["max_decoded"] = n_decoded
                st["prompt_tokens"] = initial_prompt
                st["start_time"] = now
                st["tps_samples"] = []
                st["is_active"] = True
                self.status_msg = f"Task #{id_task} active on Slot #{slot_id} ({initial_prompt:,} prompt tokens)"

            # If actively generating tokens
            if is_currently_active:
                st["is_active"] = True
                if n_decoded > st["prev_decoded"]:
                    delta_decoded = n_decoded - st["prev_decoded"]
                    st["max_decoded"] = max(st["max_decoded"], n_decoded)
                    self.session_completion += delta_decoded
                    slot_tps = delta_decoded / dt
                    st["tps_samples"].append(slot_tps)
                    total_live_tps += slot_tps
                elif n_decoded > 0 and len(st["tps_samples"]) > 0:
                    # Keep previous speed if still generating but in-between token emissions
                    slot_tps = st["tps_samples"][-1]
                    total_live_tps += slot_tps
                    
                st["prev_decoded"] = n_decoded
            else:
                # Slot has transitioned to idle
                if st["is_active"]:
                    # Task just completed!
                    if st["task_id"] and st["task_id"] not in self._seen_completed_tasks:
                        self._log_completed_task(slot_id, st, now)
                    st["is_active"] = False
                    st["prev_decoded"] = 0
            
            # State classification
            state_label = "IDLE"
            if is_currently_active:
                if n_decoded > 0:
                    state_label = "GENERATING"
                else:
                    state_label = "PROMPT"
            
            # Context calculation
            total_context_used = max(n_total_kv, st["prompt_tokens"] + n_decoded)
            ctx_pct = min(100.0, (total_context_used / max(1, n_ctx)) * 100)
            
            slot_info = {
                "slot_id": slot_id,
                "id_task": id_task,
                "state": state_label,
                "is_processing": is_processing,
                "has_next": has_next,
                "n_ctx": n_ctx,
                "n_prompt": st["prompt_tokens"],
                "n_decoded": n_decoded if is_currently_active else st["max_decoded"],
                "context_used": total_context_used,
                "context_usage_percent": ctx_pct,
                "current_speed_tps": slot_tps,
                "prompt_speed_tps": 0.0
            }
            parsed.append(slot_info)
            
        self.active_slots = parsed
        self.total_slots = len(parsed) or self.total_slots
        self.current_tok_per_sec = total_live_tps
        self.current_prompt_speed_tps = total_prompt_tps

    def _log_completed_task(self, slot_id: int, tracker: Dict[str, Any], now: float):
        task_id = tracker["task_id"]
        if not task_id or task_id in self._seen_completed_tasks:
            return
            
        self._seen_completed_tasks.add(task_id)
        prompt_tokens = tracker.get("prompt_tokens", 0)
        completion_tokens = tracker.get("max_decoded", 0)
        
        # Don't log empty 0-token tasks
        if prompt_tokens == 0 and completion_tokens == 0:
            return
            
        duration = max(0.1, now - tracker.get("start_time", now))
        samples = tracker.get("tps_samples", [])
        if samples:
            avg_speed = sum(samples) / len(samples)
        else:
            avg_speed = completion_tokens / duration if completion_tokens > 0 else 0.0
            
        record_generation_event(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            duration_sec=round(duration, 2),
            slot_id=slot_id,
            task_id=task_id if isinstance(task_id, int) else 0,
            completion_speed_tps=round(avg_speed, 2),
            model_name=self.model_name
        )
        
        self.status_msg = f"Task #{task_id} completed: {prompt_tokens:,} in, {completion_tokens:,} out ({avg_speed:.1f} tok/s in {duration:.1f}s)"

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
                self.session_prompt += sim["prompt"]
            else:
                self.current_tok_per_sec = 0.0
                self.current_prompt_speed_tps = 0.0
                self.active_slots = [{
                    "slot_id": 0, "id_task": None, "state": "IDLE", "is_processing": False,
                    "n_ctx": 131072, "n_prompt": 0, "n_decoded": 0, "context_used": 0,
                    "context_usage_percent": 0.0, "current_speed_tps": 0.0
                }]
                return
        
        # Step progress
        delta = int(sim["speed"] * self.poll_interval) + random.randint(-1, 2)
        delta = max(1, delta)
        sim["decoded"] += delta
        self.session_completion += delta
        self.current_tok_per_sec = sim["speed"] + random.uniform(-2.0, 2.0)
        
        total_ctx = sim["prompt"] + sim["decoded"]
        ctx_pct = min(100.0, (total_ctx / 131072) * 100)
        self.active_slots = [{
            "slot_id": 0,
            "id_task": self._sim_task_id,
            "state": "GENERATING",
            "is_processing": True,
            "n_ctx": 131072,
            "n_prompt": sim["prompt"],
            "n_decoded": sim["decoded"],
            "context_used": total_ctx,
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
            self.status_msg = f"Simulated Task #{self._sim_task_id} completed ({sim['prompt']} in, {sim['decoded']} out)"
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
            f"[dim]Active Slots: {sum(1 for s in self.active_slots if s.get('state') != 'IDLE')}[/dim]",
            title="[bold]LIVE SPEED[/bold]",
            box=box.ROUNDED
        )
        
        # Card 2: Today's Tokens (DB + live session)
        today_total = today.get("total_tokens", 0) + (self.session_prompt + self.session_completion)
        today_prompt = today.get("prompt_tokens", 0) + self.session_prompt
        today_comp = today.get("completion_tokens", 0) + self.session_completion
        p2 = Panel(
            f"[bold white]{today_total:,}[/bold white] tok [dim]({today.get('total_requests', 0)} logged)[/dim]\n"
            f"[cyan]In:[/cyan]  {today_prompt:,}\n"
            f"[green]Out:[/green] {today_comp:,}",
            title="[bold]TODAY'S TOKENS[/bold]",
            box=box.ROUNDED
        )
        
        # Card 3: Current Session
        sess_total = self.session_prompt + self.session_completion
        p3 = Panel(
            f"[bold white]{sess_total:,}[/bold white] tok\n"
            f"[cyan]In:[/cyan]  {self.session_prompt:,}\n"
            f"[green]Out:[/green] {self.session_completion:,}",
            title="[bold]CURRENT SESSION[/bold]",
            box=box.ROUNDED
        )
        
        # Card 4: Value Saved
        lifetime_prompt = lifetime.get("prompt_tokens", 0) + self.session_prompt
        lifetime_comp = lifetime.get("completion_tokens", 0) + self.session_completion
        lifetime_total = lifetime_prompt + lifetime_comp
        savings = self.calculate_savings(lifetime_prompt, lifetime_comp)
        p4 = Panel(
            f"[bold green]${savings:,.2f}[/bold green] saved\n"
            f"[dim]vs {self.comparison_model}[/dim]\n"
            f"[dim]Total: {lifetime_total:,} tok[/dim]",
            title="[bold]VALUE SAVED[/bold]",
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
            slots_table.add_row("Slot #0", "[dim]IDLE[/dim]", "-", "0", "0", "0.0", "[dim]░░░░░░░░░░░░░░░░ 0% (0 / 131,072)[/dim]")
        else:
            for s in self.active_slots:
                state_text = "[dim]IDLE[/dim]"
                if s.get("state") == "GENERATING":
                    state_text = "[bold green]GENERATING[/bold green]"
                elif s.get("state") == "PROMPT":
                    state_text = "[bold cyan]PROMPT PROC[/bold cyan]"
                
                pct = s.get("context_usage_percent", 0.0)
                n_ctx = s.get("n_ctx", 131072)
                used = s.get("context_used", 0)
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

        layout["middle"].update(Panel(slots_table, title="[bold]ACTIVE PROCESSING SLOTS[/bold]", box=box.ROUNDED))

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
            logs_table.add_row("-", "-", "-", "-", "-", "-", "-", "[dim]No generation logs yet (logs on completion)[/dim]")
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

        layout["logs"].update(Panel(logs_table, title="[bold]RECENT GENERATION LOGS[/bold]", box=box.ROUNDED))

        # 5. Footer / Status Line
        footer_text = Text()
        footer_text.append(" HOTKEYS: ", style="bold yellow")
        footer_text.append("[S] ", style="bold white")
        footer_text.append("Simulator  ", style="dim")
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
