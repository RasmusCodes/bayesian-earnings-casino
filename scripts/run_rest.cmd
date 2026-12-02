@echo off
rem Finishing reruns after the 2026 membership carry-forward: beat targets not yet rerun, surprises, decision.
cd /d "%~dp0.."
".venv\Scripts\python.exe" -u -W ignore scripts\run_research.py beat --targets rev_beat gm_miss ebitda_beat > logs\research_beat_rest.log 2>&1
".venv\Scripts\python.exe" -u -W ignore scripts\run_research.py surprise > logs\research_surprise2.log 2>&1
".venv\Scripts\python.exe" -u -W ignore scripts\run_research.py decision > logs\research_decision2.log 2>&1
echo done > logs\run_rest.done
