import asyncio
import time
import httpx
import random
from typing import Dict, Any, List, Optional, Set
from datetime import datetime, timezone
from backend.database import (
    record_generation_event,
    record_snapshot,
    get_today_stats,
    get_lifetime_stats,
    get_setting,
    set_setting
)

class PollerManager:
    def __init__(self):
        self.server_url = get_setting("llama_url", "http://127.0.0.1:8081").rstrip("/")
        self.poll_interval = float(get_setting("poll_interval_ms", "1000")) / 1000.0
        self.is_connected = False
        self.last_error = "Server not yet contacted"
        self.model_name = "Unknown Model"
        
        # Live state
        self.active_slots: List[Dict[str, Any]] = []
        self.total_slots: int = 1
        self.current_tok_per_sec: float = 0.0
        self.current_prompt_speed_tps: float = 0.0
        self.total_processing_tasks: int = 0
        
        # Cumulative session counters
        self.session_prompt_tokens: int = 0
        self.session_completion_tokens: int = 0
        
        # Slot state tracking for detecting task completions
        # Map: slot_id -> previous slot state dict
        self._prev_slots: Dict[int, Dict[str, Any]] = {}
        
        # Metrics fallback tracking
        self._prev_predicted_tokens_total: Optional[int] = None
        self._prev_prompt_tokens_total: Optional[int] = None
        self._prev_metrics_time: float = time.time()
        
        # Simulation mode for testing when llama.cpp is stopped
        self.simulation_mode: bool = False
        self._sim_task_id: int = 100
        self._sim_slot_state: Dict[str, Any] = {
            "id": 0, "id_task": 0, "is_processing": False, "n_decoded": 0,
            "target_decoded": 0, "n_prompt_tokens": 0, "t_start": 0, "speed": 35.0
        }
        
        # WebSocket clients
        self._ws_subscribers: Set[Any] = set()
        self._running = False
        self._poller_task: Optional[asyncio.Task] = None
        self._snapshot_interval_counter = 0

    def register_ws(self, ws):
        self._ws_subscribers.add(ws)

    def unregister_ws(self, ws):
        self._ws_subscribers.discard(ws)

    async def broadcast_state(self, payload: Dict[str, Any]):
        if not self._ws_subscribers:
            return
        dead = []
        for ws in self._ws_subscribers:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._ws_subscribers.discard(ws)

    def set_server_url(self, url: str):
        self.server_url = url.rstrip("/")
        set_setting("llama_url", self.server_url)

    def set_poll_interval(self, interval_ms: int):
        self.poll_interval = max(0.2, interval_ms / 1000.0)
        set_setting("poll_interval_ms", str(interval_ms))

    def toggle_simulation(self, enabled: Optional[bool] = None) -> bool:
        if enabled is None:
            self.simulation_mode = not self.simulation_mode
        else:
            self.simulation_mode = enabled
        if self.simulation_mode:
            self.model_name = "Qwen2.5-7B-Instruct (Simulated)"
            self.is_connected = True
            self.last_error = ""
        else:
            self.model_name = "Unknown Model"
        return self.simulation_mode

    def get_current_payload(self) -> Dict[str, Any]:
        today_stats = get_today_stats()
        lifetime_stats = get_lifetime_stats()
        
        return {
            "type": "telemetry",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "server": {
                "url": self.server_url,
                "is_connected": self.is_connected,
                "model_name": self.model_name,
                "last_error": self.last_error,
                "simulation_mode": self.simulation_mode
            },
            "live": {
                "tok_per_sec": round(self.current_tok_per_sec, 2),
                "prompt_speed_tps": round(self.current_prompt_speed_tps, 2),
                "active_processing_count": self.total_processing_tasks,
                "total_slots": self.total_slots,
                "slots": self.active_slots
            },
            "session": {
                "prompt_tokens": self.session_prompt_tokens,
                "completion_tokens": self.session_completion_tokens,
                "total_tokens": self.session_prompt_tokens + self.session_completion_tokens
            },
            "today": today_stats,
            "lifetime": lifetime_stats
        }

    async def start(self):
        if self._running:
            return
        self._running = True
        self._poller_task = asyncio.create_task(self._poll_loop())

    async def stop(self):
        self._running = False
        if self._poller_task:
            self._poller_task.cancel()

    async def _poll_loop(self):
        while self._running:
            try:
                if self.simulation_mode:
                    await self._step_simulation()
                else:
                    await self._poll_llama_server()
                
                # Periodically record snapshot (every ~5 seconds)
                self._snapshot_interval_counter += 1
                if self._snapshot_interval_counter >= 5:
                    self._snapshot_interval_counter = 0
                    today = get_today_stats()
                    record_snapshot(
                        prompt_tokens_total=today.get("prompt_tokens", 0),
                        completion_tokens_total=today.get("completion_tokens", 0),
                        current_tok_per_sec=self.current_tok_per_sec,
                        active_slots=self.total_processing_tasks
                    )
                
                # Broadcast payload to WebSockets
                payload = self.get_current_payload()
                await self.broadcast_state(payload)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.is_connected = False
                self.last_error = str(e)
            
            await asyncio.sleep(self.poll_interval)

    async def _poll_llama_server(self):
        async with httpx.AsyncClient(timeout=1.5) as client:
            # 1. Check health / props / models
            try:
                if self.model_name in ("Unknown Model", "llama.cpp model", "", None):
                    try:
                        m_resp = await client.get(f"{self.server_url}/v1/models")
                        if m_resp.status_code == 200:
                            m_data = m_resp.json()
                            if "data" in m_data and len(m_data["data"]) > 0:
                                self.model_name = m_data["data"][0].get("id", "llama.cpp")
                    except Exception:
                        pass

                    if self.model_name in ("Unknown Model", "llama.cpp model", "", None):
                        try:
                            resp = await client.get(f"{self.server_url}/props")
                            if resp.status_code == 200:
                                props = resp.json()
                                self.total_slots = props.get("total_slots", self.total_slots)
                                self.model_name = props.get("model_alias", props.get("model", "llama.cpp"))
                        except Exception:
                            pass
                
                # 2. Poll /slots (primary source for active tokens and speed)
                slots_resp = await client.get(f"{self.server_url}/slots")
                if slots_resp.status_code == 200:
                    self.is_connected = True
                    self.last_error = ""
                    slots_data = slots_resp.json()
                    await self._process_slots_data(slots_data)
                    return
                elif slots_resp.status_code == 404:
                    await self._fallback_metrics_poll(client)
                else:
                    self.is_connected = False
                    self.last_error = f"HTTP {slots_resp.status_code}"
            except httpx.ConnectError:
                self.is_connected = False
                self.last_error = f"Cannot connect to {self.server_url} (is llama.cpp running?)"
                self.current_tok_per_sec = 0.0
                self.current_prompt_speed_tps = 0.0
                self.total_processing_tasks = 0
                self.active_slots = []
            except Exception as e:
                self.is_connected = False
                self.last_error = str(e)
                self.current_tok_per_sec = 0.0
                self.current_prompt_speed_tps = 0.0
                self.total_processing_tasks = 0

    async def _process_slots_data(self, slots_data: List[Dict[str, Any]]):
        now = time.time()
        active_count = 0
        total_live_tps = 0.0
        total_live_prompt_tps = 0.0
        
        parsed_slots = []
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
            
            n_prompt = slot.get("n_prompt_tokens", slot.get("n_prompt_tokens_processed", 0))
            if n_prompt == 0:
                n_prompt = slot.get("n_prompt_tokens_processed", 0)
            
            t_start_gen = slot.get("t_start_generation", 0.0)
            t_start_proc = slot.get("t_start_processing", 0.0)
            
            slot_tps = 0.0
            slot_prompt_tps = 0.0
            
            # Status determination
            state = "IDLE"
            if is_processing or has_next:
                active_count += 1
                if n_decoded > 0 and t_start_gen > 0:
                    state = "GENERATING"
                    elapsed_gen = max(0.001, now - t_start_gen)
                    slot_tps = n_decoded / elapsed_gen
                    total_live_tps += slot_tps
                elif n_prompt > 0:
                    state = "PROCESSING_PROMPT"
                    if t_start_proc > 0:
                        elapsed_proc = max(0.001, (t_start_gen or now) - t_start_proc)
                        slot_prompt_tps = n_prompt / elapsed_proc
                        total_live_prompt_tps += slot_prompt_tps
            
            ctx_percent = round(min(100.0, ((n_prompt + n_decoded) / max(1, n_ctx)) * 100), 1)
            
            slot_info = {
                "slot_id": slot_id,
                "id_task": id_task,
                "state": state,
                "is_processing": is_processing,
                "n_ctx": n_ctx,
                "n_prompt": n_prompt,
                "n_decoded": n_decoded,
                "n_remain": n_remain,
                "context_usage_percent": ctx_percent,
                "current_speed_tps": round(slot_tps, 2),
                "prompt_speed_tps": round(slot_prompt_tps, 2)
            }
            parsed_slots.append(slot_info)
            
            # Detect task completion:
            # If prev slot was processing and now it is idle or id_task changed
            prev = self._prev_slots.get(slot_id)
            if prev and (prev.get("is_processing") or prev.get("n_decoded", 0) > 0):
                if not is_processing or (id_task != prev.get("id_task")):
                    # Task finished!
                    comp_tokens = prev.get("n_decoded", 0)
                    prompt_toks = prev.get("n_prompt", 0)
                    if comp_tokens > 0 or prompt_toks > 0:
                        dur = max(0.1, prev.get("elapsed_gen", 1.0))
                        speed = prev.get("current_speed_tps", 0.0)
                        
                        # Record event to SQLite
                        record_generation_event(
                            prompt_tokens=prompt_toks,
                            completion_tokens=comp_tokens,
                            duration_sec=round(dur, 2),
                            slot_id=slot_id,
                            task_id=prev.get("id_task", 0),
                            completion_speed_tps=round(speed, 2),
                            model_name=self.model_name
                        )
                        self.session_prompt_tokens += prompt_toks
                        self.session_completion_tokens += comp_tokens
            
            # Save state for next tick
            slot_info["elapsed_gen"] = (now - t_start_gen) if (t_start_gen and state == "GENERATING") else 1.0
            self._prev_slots[slot_id] = slot_info
            
        self.active_slots = parsed_slots
        self.total_slots = len(parsed_slots) or self.total_slots
        self.total_processing_tasks = active_count
        self.current_tok_per_sec = total_live_tps
        self.current_prompt_speed_tps = total_live_prompt_tps

    async def _fallback_metrics_poll(self, client: httpx.AsyncClient):
        """Fallback to Prometheus /metrics endpoint if /slots is unavailable"""
        try:
            m_resp = await client.get(f"{self.server_url}/metrics")
            if m_resp.status_code == 200:
                self.is_connected = True
                self.last_error = ""
                now = time.time()
                prompt_total = 0
                predicted_total = 0
                for line in m_resp.text.splitlines():
                    if line.startswith("llamacpp:prompt_tokens_total"):
                        prompt_total = int(float(line.split()[1]))
                    elif line.startswith("llamacpp:tokens_predicted_total"):
                        predicted_total = int(float(line.split()[1]))
                
                # Calculate delta speed
                if self._prev_predicted_tokens_total is not None:
                    delta_tokens = predicted_total - self._prev_predicted_tokens_total
                    delta_prompt = prompt_total - self._prev_prompt_tokens_total
                    delta_time = max(0.001, now - self._prev_metrics_time)
                    
                    if delta_tokens > 0:
                        self.current_tok_per_sec = delta_tokens / delta_time
                        self.session_completion_tokens += delta_tokens
                        # If a batch finished, record it
                        record_generation_event(
                            prompt_tokens=delta_prompt,
                            completion_tokens=delta_tokens,
                            duration_sec=round(delta_time, 2),
                            completion_speed_tps=round(self.current_tok_per_sec, 2),
                            model_name=self.model_name
                        )
                    else:
                        self.current_tok_per_sec = 0.0
                    
                    if delta_prompt > 0:
                        self.session_prompt_tokens += delta_prompt
                
                self._prev_predicted_tokens_total = predicted_total
                self._prev_prompt_tokens_total = prompt_total
                self._prev_metrics_time = now
        except Exception as e:
            self.is_connected = False
            self.last_error = str(e)

    async def _step_simulation(self):
        """Generates realistic mock generation activity when llama.cpp is not running"""
        self.is_connected = True
        self.last_error = ""
        sim = self._sim_slot_state
        now = time.time()
        
        if not sim["is_processing"]:
            # Random chance to start a new simulated request
            if random.random() < 0.35:
                self._sim_task_id += 1
                sim["id_task"] = self._sim_task_id
                sim["is_processing"] = True
                sim["n_prompt_tokens"] = random.randint(120, 650)
                sim["target_decoded"] = random.randint(80, 450)
                sim["n_decoded"] = 0
                sim["t_start"] = now
                sim["speed"] = random.uniform(28.0, 52.0)
                self.current_prompt_speed_tps = random.uniform(200.0, 600.0)
            else:
                self.current_tok_per_sec = 0.0
                self.current_prompt_speed_tps = 0.0
                self.total_processing_tasks = 0
                self.active_slots = [{
                    "slot_id": 0, "id_task": 0, "state": "IDLE", "is_processing": False,
                    "n_ctx": 8192, "n_prompt": 0, "n_decoded": 0, "n_remain": 0,
                    "context_usage_percent": 0.0, "current_speed_tps": 0.0, "prompt_speed_tps": 0.0
                }]
                return
        
        # In processing
        step_tokens = int(sim["speed"] * self.poll_interval) + random.randint(-1, 2)
        step_tokens = max(1, step_tokens)
        sim["n_decoded"] += step_tokens
        self.current_tok_per_sec = sim["speed"] + random.uniform(-2.5, 2.5)
        self.total_processing_tasks = 1
        
        n_ctx = 8192
        ctx_pct = round(min(100.0, ((sim["n_prompt_tokens"] + sim["n_decoded"]) / n_ctx) * 100), 1)
        
        self.active_slots = [{
            "slot_id": 0,
            "id_task": sim["id_task"],
            "state": "GENERATING",
            "is_processing": True,
            "n_ctx": n_ctx,
            "n_prompt": sim["n_prompt_tokens"],
            "n_decoded": sim["n_decoded"],
            "n_remain": max(0, sim["target_decoded"] - sim["n_decoded"]),
            "context_usage_percent": ctx_pct,
            "current_speed_tps": round(self.current_tok_per_sec, 2),
            "prompt_speed_tps": 0.0
        }]
        
        # Check if simulated task completed
        if sim["n_decoded"] >= sim["target_decoded"]:
            duration = max(0.5, now - sim["t_start"])
            record_generation_event(
                prompt_tokens=sim["n_prompt_tokens"],
                completion_tokens=sim["n_decoded"],
                duration_sec=round(duration, 2),
                slot_id=0,
                task_id=sim["id_task"],
                completion_speed_tps=round(sim["speed"], 2),
                model_name=self.model_name
            )
            self.session_prompt_tokens += sim["n_prompt_tokens"]
            self.session_completion_tokens += sim["n_decoded"]
            sim["is_processing"] = False

# Global single instance
poller_manager = PollerManager()
