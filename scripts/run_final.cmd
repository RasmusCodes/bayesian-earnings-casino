@echo off
rem Final outcome reruns with the 2026 extension linked (test-period numbers are seed-fixed and unchanged).
cd /d "%~dp0.."
".venv\Scripts\python.exe" -u -W ignore scripts\run_research.py beat > logs\research_beat_final.log 2>&1
".venv\Scripts\python.exe" -u -W ignore scripts\run_research.py surprise > logs\research_surprise_final.log 2>&1
".venv\Scripts\python.exe" -u -W ignore scripts\run_research.py decision > logs\research_decision_final.log 2>&1
echo done > logs\run_final.done
