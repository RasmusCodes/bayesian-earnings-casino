@echo off
rem Full research batch (all pre-registered sections), detached-friendly: output goes to logs\research_all.log
cd /d "%~dp0.."
".venv\Scripts\python.exe" -u -W ignore scripts\run_research.py all > logs\research_all.log 2>&1
echo exit %ERRORLEVEL% >> logs\research_all.log
