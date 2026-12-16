@echo off
cd /d "%~dp0"
set LOG=diagnose_log.txt
> %LOG% echo === where python / py ===
where python >> %LOG% 2>&1
where py >> %LOG% 2>&1
set PY=python
python -c "print(1)" >nul 2>&1 || set PY=py
>> %LOG% echo Using: %PY%
%PY% diagnose.py >> %LOG% 2>&1
>> %LOG% echo Exit code: %ERRORLEVEL%
type %LOG%
pause
