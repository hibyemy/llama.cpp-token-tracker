import pytest
import os
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.app import app
from backend.database import (
    init_db,
    record_generation_event,
    get_recent_events,
    get_today_stats,
    get_lifetime_stats,
    export_events_csv,
    clear_all_events
)
from backend.poller import poller_manager

client = TestClient(app)

def test_database_operations():
    init_db()
    clear_all_events()
    
    # Record test generation
    event_id = record_generation_event(
        prompt_tokens=250,
        completion_tokens=150,
        duration_sec=3.5,
        slot_id=0,
        task_id=1,
        prompt_speed_tps=300.0,
        completion_speed_tps=42.8,
        model_name="Qwen2.5-7B-Instruct"
    )
    assert event_id > 0
    
    events = get_recent_events(10)
    assert len(events) == 1
    assert events[0]["prompt_tokens"] == 250
    assert events[0]["completion_tokens"] == 150
    assert events[0]["total_tokens"] == 400
    assert events[0]["model_name"] == "Qwen2.5-7B-Instruct"
    
    today = get_today_stats()
    assert today["total_requests"] == 1
    assert today["prompt_tokens"] == 250
    assert today["completion_tokens"] == 150
    assert today["total_tokens"] == 400

    lifetime = get_lifetime_stats()
    assert lifetime["total_tokens"] == 400

    csv_data = export_events_csv()
    assert "prompt_tokens" in csv_data
    assert "Qwen2.5-7B-Instruct" in csv_data

def test_api_status_endpoint():
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert "server" in data
    assert "live" in data
    assert "today" in data
    assert "session" in data

def test_api_events_endpoint():
    response = client.get("/api/events")
    assert response.status_code == 200
    data = response.json()
    assert "events" in data
    assert len(data["events"]) >= 1

def test_api_history_endpoints():
    r1 = client.get("/api/history/hourly")
    assert r1.status_code == 200
    assert "hourly" in r1.json()

    r2 = client.get("/api/history/daily")
    assert r2.status_code == 200
    assert "daily" in r2.json()

def test_api_settings_and_simulation():
    # Test settings update
    resp = client.post("/api/settings", json={"cost_input_per_m": 4.5, "cost_output_per_m": 18.0})
    assert resp.status_code == 200
    assert resp.json()["settings"]["cost_input_per_m"] == "4.5"
    
    # Test simulation toggle
    resp_sim = client.post("/api/simulation", json={"enabled": True})
    assert resp_sim.status_code == 200
    assert resp_sim.json()["simulation_mode"] is True

    # Disable simulation
    resp_sim_off = client.post("/api/simulation", json={"enabled": False})
    assert resp_sim_off.status_code == 200
    assert resp_sim_off.json()["simulation_mode"] is False

def test_api_export_csv():
    resp = client.get("/api/export/csv")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")
