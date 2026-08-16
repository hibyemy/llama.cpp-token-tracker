import uvicorn
import webbrowser
import threading
import time
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def open_browser():
    time.sleep(1.2)
    url = "http://127.0.0.1:8765"
    print(f"[Tracker] Opening dashboard in browser: {url}")
    try:
        webbrowser.open(url)
    except Exception as e:
        print(f"[Tracker] Could not open browser automatically: {e}")

if __name__ == "__main__":
    print("=" * 60)
    print("  llama.cpp Live Token Usage Tracker & Dashboard")
    print("  Monitoring target: http://127.0.0.1:8081")
    print("  Web Dashboard:     http://127.0.0.1:8765")
    print("=" * 60)
    
    # Open browser on startup
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Run Uvicorn server
    uvicorn.run(
        "backend.app:app",
        host="127.0.0.1",
        port=8765,
        reload=False,
        log_level="info"
    )
