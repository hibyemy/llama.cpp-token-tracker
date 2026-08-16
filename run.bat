@echo off
title llama.cpp Token Usage Tracker (TUI)
cd /d "%~dp0"
echo ======================================================
echo Starting Lightweight llama.cpp Token Tracker (TUI)...
echo Press 'S' to test simulator, 'R' to reset, 'Q' to quit
echo ======================================================
python tracker_tui.py
pause
