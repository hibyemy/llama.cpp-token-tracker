# llama.cpp Token Usage Tracker

A lightweight, non-intrusive real-time token tracking monitor and analytics tool for local `llama.cpp` server instances.

The application connects directly to the native monitoring endpoints of `llama-server` (`/slots`, `/metrics`, `/props`, `/health`) to measure throughput, active context window utilization, and token consumption with zero proxy latency or configuration overhead.

---

## Features

- **Real-Time Telemetry**: Instantaneous generation speed (tokens/second), prompt processing throughput, and active slot decoding counters.
- **Slot and KV Cache Inspector**: Monitors slot status (`IDLE`, `PROCESSING_PROMPT`, `GENERATING`), decoded tokens, and context window fill percentage in real time.
- **Persistent Analytics**: Stores prompt tokens (input) and completion tokens (output) in a local SQLite database across sessions and restarts.
- **Cost Comparison**: Calculates estimated cost savings relative to commercial API providers (configured by default to Claude Opus 4.6 at $15.00 input / $75.00 output per million tokens).
- **Multiple Interfaces**:
  - **Terminal User Interface (TUI)**: Low-overhead Rich-based console interface suitable for resource-constrained systems (negligible memory and zero VRAM impact).
  - **Web Dashboard**: Interactive web interface with real-time speed sparklines, 24-hour hourly bar charts, 30-day daily usage trends, and request log filtering.
- **Test Simulator**: Built-in mock traffic generator for interface preview and testing without an active `llama.cpp` instance.
- **Data Export**: Export completed generation logs in CSV and JSON formats.

---

## Architecture

```
+-------------------------------------------------------------+
|                     llama.cpp Server                        |
|                   http://127.0.0.1:8081                     |
|            (/slots, /metrics, /props, /health)              |
+-------------------------------------------------------------+
                              ^
                              | HTTP Polling (0.5s - 1.0s)
+-------------------------------------------------------------+
|                      Token Tracker                          |
|  +-------------------------------------------------------+  |
|  | Poller Engine & Telemetry State                       |  |
|  +-------------------------------------------------------+  |
|  | SQLite Storage (events, snapshots, lifetime metrics)  |  |
|  +-------------------------------------------------------+  |
|  | Interfaces:                                           |  |
|  |   1. Terminal UI (Rich)                               |  |
|  |   2. Web Dashboard (FastAPI + WebSocket + Chart.js)   |  |
|  +-------------------------------------------------------+  |
+-------------------------------------------------------------+
```

---

## Installation

### Prerequisites
- Python 3.10 or later

### Setup
Clone the repository and install the required dependencies:

```bash
git clone https://github.com/hibyemy/llama.cpp-token-tracker.git
cd llama.cpp-token-tracker
pip install -r requirements.txt
```

---

## Usage

### 1. Terminal User Interface (Recommended)

Run the lightweight console dashboard:

```bash
python tracker_tui.py
```

On Windows, you can also launch via `run.bat`.

#### Keyboard Controls
| Key | Action |
|---|---|
| `S` | Toggle Test Simulator mode |
| `R` | Reset current session token counter |
| `Q` | Exit tracker cleanly |

To specify a custom `llama.cpp` server address:
```bash
python tracker_tui.py http://127.0.0.1:8081
```

---

### 2. Web Dashboard Interface

To launch the web interface:

```bash
python start.py
```

The web dashboard will be available at `http://127.0.0.1:8765`.

---

## llama.cpp Server Configuration

Ensure your `llama-server` instance is started with slot tracking enabled (standard in recent `llama.cpp` builds):

```bash
llama-server -m /path/to/model.gguf --port 8081 -c 8192 --slots
```

If your server runs on a different port or host, update the target URL in the Terminal UI argument or via the Web Dashboard Settings panel.

---

## Project Structure

```
llama.cpp-token-tracker/
├── backend/
│   ├── app.py           # FastAPI application and WebSocket endpoint
│   ├── database.py      # SQLite database access and persistence layer
│   ├── poller.py        # Async poller engine and mock generator
│   └── tests/           # Automated test suite
├── frontend/
│   ├── index.html       # Web dashboard markup
│   ├── style.css        # Dashboard stylesheet
│   └── app.js           # WebSocket client and Chart.js integration
├── tracker_tui.py       # Terminal User Interface application
├── start.py             # Web dashboard launcher
├── run.bat              # Windows batch launcher
├── requirements.txt     # Dependency list
├── .gitignore           # Git ignore configuration
└── README.md            # Project documentation
```

---

## Running Tests

Execute the test suite using pytest:

```bash
python -m pytest backend/tests/
```

---

## License

This project is licensed under the MIT License.
