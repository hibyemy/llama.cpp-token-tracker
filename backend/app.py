import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Response, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any

from backend.database import (
    init_db,
    get_recent_events,
    get_today_stats,
    get_lifetime_stats,
    get_hourly_history,
    get_daily_history,
    get_settings,
    set_setting,
    export_events_csv,
    clear_all_events
)
from backend.poller import poller_manager

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    init_db()
    await poller_manager.start()
    yield
    # Shutdown
    await poller_manager.stop()

app = FastAPI(
    title="llama.cpp Token Tracker",
    description="Real-time live token usage telemetry & analytics for local llama.cpp instances",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SettingsUpdate(BaseModel):
    llama_url: Optional[str] = None
    poll_interval_ms: Optional[int] = None
    comparison_model: Optional[str] = None
    cost_input_per_m: Optional[float] = None
    cost_output_per_m: Optional[float] = None

class SimulationToggle(BaseModel):
    enabled: Optional[bool] = None

# WebSocket endpoint for real-time telemetry streaming
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    poller_manager.register_ws(websocket)
    # Send immediate state on connection
    try:
        await websocket.send_json(poller_manager.get_current_payload())
        while True:
            # Keep connection open & listen for potential client ping/commands
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        poller_manager.unregister_ws(websocket)
    except Exception:
        poller_manager.unregister_ws(websocket)

# REST Endpoints
@app.get("/api/status")
async def get_status():
    return poller_manager.get_current_payload()

@app.get("/api/events")
async def get_events(limit: int = Query(default=50, ge=1, le=500)):
    return {"events": get_recent_events(limit=limit)}

@app.get("/api/history/hourly")
async def get_history_hourly(hours: int = Query(default=24, ge=1, le=168)):
    return {"hourly": get_hourly_history(hours=hours)}

@app.get("/api/history/daily")
async def get_history_daily(days: int = Query(default=30, ge=1, le=365)):
    return {"daily": get_daily_history(days=days)}

@app.get("/api/settings")
async def get_all_settings():
    return {"settings": get_settings()}

@app.post("/api/settings")
async def update_settings(payload: SettingsUpdate):
    if payload.llama_url is not None:
        poller_manager.set_server_url(payload.llama_url)
    if payload.poll_interval_ms is not None:
        poller_manager.set_poll_interval(payload.poll_interval_ms)
    if payload.comparison_model is not None:
        set_setting("comparison_model", payload.comparison_model)
    if payload.cost_input_per_m is not None:
        set_setting("cost_input_per_m", str(payload.cost_input_per_m))
    if payload.cost_output_per_m is not None:
        set_setting("cost_output_per_m", str(payload.cost_output_per_m))
    return {"status": "ok", "settings": get_settings()}

@app.post("/api/simulation")
async def toggle_simulation(payload: SimulationToggle):
    is_active = poller_manager.toggle_simulation(payload.enabled)
    return {"status": "ok", "simulation_mode": is_active}

@app.post("/api/reset-session")
async def reset_session():
    poller_manager.session_prompt_tokens = 0
    poller_manager.session_completion_tokens = 0
    return {"status": "ok"}

@app.post("/api/clear-history")
async def clear_history():
    clear_all_events()
    poller_manager.session_prompt_tokens = 0
    poller_manager.session_completion_tokens = 0
    return {"status": "ok"}

@app.get("/api/export/csv")
async def export_csv():
    csv_data = export_events_csv()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=llama_token_usage.csv"}
    )

@app.get("/api/export/json")
async def export_json():
    events = get_recent_events(limit=10000)
    return JSONResponse(
        content=events,
        headers={"Content-Disposition": "attachment; filename=llama_token_usage.json"}
    )

# Static Frontend Hosting
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/")
async def root():
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return PlainTextResponse("Frontend files not found. Ensure frontend/index.html exists.")
