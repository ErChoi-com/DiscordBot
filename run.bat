@echo off
setlocal

cd /d "%~dp0"

set "LAST_START_FILE=%~dp0.last_start.txt"
set "START_LOCK_DIR=%~dp0.start.lock"
set "ARG_FORCERUN=0"
set "ARG_SCHEDULER=0"
set "ARG_REFUSE_ELEVATED=0"
for %%A in (%*) do (
  if /i "%%~A"=="forcerun" set "ARG_FORCERUN=1"
  if /i "%%~A"=="scheduler" set "ARG_SCHEDULER=1"
  if /i "%%~A"=="noelevated" set "ARG_REFUSE_ELEVATED=1"
)

rem Detect elevated / Session 0 execution context BEFORE any other work.
rem Chrome profile locks created by an elevated or Session-0 owner (common with
rem Task Scheduler "Run with highest privileges") are unkillable from a normal
rem user session and cause recurring hidden py/chrome profile-lock churn.
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$sid = [System.Diagnostics.Process]::GetCurrentProcess().SessionId; $elevated = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator); if ($sid -eq 0 -or $elevated) { Write-Output ('[run.bat] Detected session=' + $sid + ' elevated=' + $elevated); exit 30 }; exit 0"
if errorlevel 30 (
  if "%ARG_SCHEDULER%"=="1" (
    echo [run.bat] Note: elevated/Session 0 context under scheduler mode - expected but profile locks made here belong to this context.
  ) else (
    echo [run.bat] WARNING: running elevated or in Session 0. Chrome profile locks created
    echo [run.bat] in this context may be unkillable from a normal user session, causing
    echo [run.bat] persistent profile-lock failures. Common cause: Task Scheduler task with
    echo [run.bat] "Run with highest privileges". Prefer starting the bot from a normal shell.
  )
  if "%ARG_REFUSE_ELEVATED%"=="1" (
    echo [run.bat] Refusing to start: noelevated flag set.
    exit /b 1
  )
  if /i "%REDDIT_BOT_REFUSE_ELEVATED%"=="1" (
    echo [run.bat] Refusing to start: REDDIT_BOT_REFUSE_ELEVATED=1.
    exit /b 1
  )
)

if "%ARG_FORCERUN%"=="1" if exist "%START_LOCK_DIR%" (
  echo [run.bat] forcerun: removing stale start lock.
  rmdir "%START_LOCK_DIR%" >nul 2>nul
)

rem A launcher that dies mid-run, from a reboot or a hard kill, never reaches
rem :release_lock, and the folder it leaves would make every later run skip.
rem The lock only covers the checks, syncs and launch, which take seconds, so
rem one older than 10 minutes has no owner.
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "if ((Test-Path $env:START_LOCK_DIR) -and ([IO.Directory]::GetLastWriteTime($env:START_LOCK_DIR) -lt (Get-Date).AddMinutes(-10))) { exit 40 }; exit 0"
if errorlevel 40 (
  echo [run.bat] Removing a start lock older than 10 minutes.
  rmdir "%START_LOCK_DIR%" >nul 2>nul
)

2>nul mkdir "%START_LOCK_DIR%"
if errorlevel 1 (
  echo [run.bat] Another launcher is already evaluating startup. Skipping.
  exit /b 0
)
set "LOCK_HELD=1"

if "%ARG_FORCERUN%"=="1" (
  echo [run.bat] forcerun: killing any existing bot process...
  powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$pidPath = '.bot.pid'; $lockPath = '.bot.lock'; $candidatePids = @(); if (Test-Path $pidPath) { try { $value = (Get-Content $pidPath -ErrorAction Stop | Select-Object -First 1).Trim(); if ($value -match '^[0-9]+$') { $candidatePids += [int]$value } } catch {} }; if (Test-Path $lockPath) { try { $lockRaw = (Get-Content $lockPath -ErrorAction Stop | Select-Object -First 1).Trim(); if ($lockRaw.StartsWith('{')) { $lockJson = $lockRaw | ConvertFrom-Json -ErrorAction Stop; if ($lockJson.pid -match '^[0-9]+$') { $candidatePids += [int]$lockJson.pid } } elseif ($lockRaw -match '^[0-9]+$') { $candidatePids += [int]$lockRaw } } catch {} }; $candidatePids = $candidatePids | Select-Object -Unique; foreach ($procId in $candidatePids) { $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue; if ($proc) { Write-Output ('[run.bat] Killing PID ' + $procId + ' from runtime ownership files.'); Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue } }; Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(pythonw?|py)(\.exe)?$' -and $_.CommandLine -and ($_.CommandLine -match 'src[/\\]app\.py' -or $_.CommandLine -match 'rebuilt_app[/\\]src[/\\]app\.py') } | ForEach-Object { Write-Output ('[run.bat] Killing PID ' + $_.ProcessId + ' (detected via WMI).'); Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; Start-Sleep -Milliseconds 1500; $remaining = Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(pythonw?|py)(\.exe)?$' -and $_.CommandLine -and ($_.CommandLine -match 'src[/\\]app\.py' -or $_.CommandLine -match 'rebuilt_app[/\\]src[/\\]app\.py') }; if ($remaining) { Write-Output '[run.bat] forcerun failed: one or more bot processes survived kill attempts.'; foreach ($proc in $remaining) { Write-Output ('[run.bat] survivor PID ' + $proc.ProcessId + ' :: ' + $proc.Name) }; Write-Output '[run.bat] Hint: process may be elevated (Task Scheduler "Run with highest privileges"). Start this shell as Administrator or disable elevation for that task.'; exit 20 }; foreach ($path in @($pidPath, $lockPath)) { if (Test-Path $path) { try { Remove-Item -Force $path -ErrorAction Stop; Write-Output ('[run.bat] Removed stale file: ' + $path) } catch { Write-Output ('[run.bat] Could not remove ' + $path + ' (it may be in use).') } } }"
  if errorlevel 20 (
    call :release_lock
    exit /b 1
  )
  goto :start_bot
)

echo [run.bat] Checking whether the bot should start...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$existing = Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(pythonw?|py)(\.exe)?$' -and $_.CommandLine -and ($_.CommandLine -match 'src[/\\]app\.py' -or $_.CommandLine -match 'rebuilt_app[/\\]src[/\\]app\.py') }; if ($existing) { $lastStartFile = $env:LAST_START_FILE; if (Test-Path $lastStartFile) { try { $lastStart = [DateTimeOffset]::Parse((Get-Content $lastStartFile -ErrorAction Stop | Select-Object -First 1).Trim()); $elapsed = (Get-Date) - $lastStart.LocalDateTime; if ($elapsed.TotalHours -lt 24) { Write-Output ('[run.bat] Bot is running and last start was ' + $lastStart.ToString('u') + '. Skipping restart.'); exit 10 } } catch {} }; Write-Output ('[run.bat] Bot is running but 24h+ since last start. Graceful restart...'); foreach ($proc in $existing) { Write-Output ('[run.bat] Requesting graceful stop for PID ' + $proc.ProcessId); try { Stop-Process -Id $proc.ProcessId -ErrorAction Stop } catch { Write-Output ('[run.bat] Graceful stop failed, will force kill.') } }; Start-Sleep -Seconds 5; $survivors = Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(pythonw?|py)(\.exe)?$' -and $_.CommandLine -and ($_.CommandLine -match 'src[/\\]app\.py' -or $_.CommandLine -match 'rebuilt_app[/\\]src[/\\]app\.py') }; if ($survivors) { Write-Output '[run.bat] Bot still running after graceful wait. Force killing.'; foreach ($proc in $survivors) { Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue } ; Start-Sleep -Milliseconds 1500 }; exit 0 } else { Write-Output '[run.bat] No bot process found. Starting fresh.'; exit 0 }"
set "CHECK_EXIT=%ERRORLEVEL%"
if "%CHECK_EXIT%"=="10" (
  call :release_lock
  exit /b 0
)

:start_bot

echo [run.bat] Syncing ATS company lists...
if defined PYTHON_EXE (
  "%PYTHON_EXE%" scripts\sync_ats_companies.py
) else (
  py -3 scripts\sync_ats_companies.py
)

echo [run.bat] Syncing vendor/JobSpy...
if defined PYTHON_EXE (
  "%PYTHON_EXE%" scripts\sync_jobspy.py
) else (
  py -3 scripts\sync_jobspy.py
)

if not defined PYTHON_EXE (
  where py >nul 2>nul
  if errorlevel 1 (
    echo [run.bat] ERROR: PYTHON_EXE is not set and py launcher was not found.
    echo [run.bat] Set PYTHON_EXE to a non-virtual interpreter path and try again.
    call :release_lock
    exit /b 1
  )
)

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Set-Content -Path $env:LAST_START_FILE -Value (Get-Date -Format o) -Encoding ascii"

if not exist "%~dp0logs" mkdir "%~dp0logs"
rem Keep one previous generation so the console log cannot grow unbounded
rem across the daily scheduler restarts.
if exist "%~dp0logs\bot_console.log" for %%F in ("%~dp0logs\bot_console.log") do if %%~zF GTR 5242880 (
  copy /y "%~dp0logs\bot_console.log" "%~dp0logs\bot_console.log.1" >nul
  type nul > "%~dp0logs\bot_console.log"
)

rem Unbuffered, as run.py (-u) and deploy/discordbot.service already are: with
rem stdout redirected to the log, print() output otherwise sits in an 8KB
rem buffer for minutes, so the log stops mid-event while stderr keeps going.
set "PYTHONUNBUFFERED=1"

if defined PYTHON_EXE (
  echo [run.bat] Starting bot with: "%PYTHON_EXE%" src\app.py
  if "%ARG_SCHEDULER%"=="1" (
    echo [run.bat] Scheduler mode: running bot in foreground so Task Scheduler can enforce single instance.
    rem Release now, not when the bot exits: a reboot would leave the lock behind.
    call :release_lock
    set "LOCK_HELD=0"
    "%PYTHON_EXE%" src\app.py >> "%~dp0logs\bot_console.log" 2>&1
  ) else (
    rem The detached window's stdout/stderr previously went nowhere, hiding
    rem startup failures (Chrome launch, browser fallback errors, etc). Log it.
    rem Launched through run_hidden.vbs rather than "start": "start" asks for a
    rem console, and on Windows 11 the default terminal application draws that
    rem as a visible window. The command travels in an environment variable so
    rem its nested quotes and >> redirection survive intact.
    rem The carets and the doubled closing quote are required: without them cmd
    rem takes >> as a redirect of "set" itself and the stored command is cut off.
    set "BOT_LAUNCH_CMD=cmd /c ""%PYTHON_EXE%" src\app.py ^>^> "%~dp0logs\bot_console.log" 2^>^&1""
    call :launch_hidden
    timeout /t 1 /nobreak >nul
  )
) else (
  echo [run.bat] Starting bot with: py -3 src\app.py
  if "%ARG_SCHEDULER%"=="1" (
    echo [run.bat] Scheduler mode: running bot in foreground so Task Scheduler can enforce single instance.
    call :release_lock
    set "LOCK_HELD=0"
    py -3 src\app.py >> "%~dp0logs\bot_console.log" 2>&1
  ) else (
    set "BOT_LAUNCH_CMD=cmd /c "py -3 src\app.py ^>^> "%~dp0logs\bot_console.log" 2^>^&1""
    call :launch_hidden
    timeout /t 1 /nobreak >nul
  )
)

rem Skipped after a scheduler-mode run: the lock there now would be another
rem launcher's.
if "%LOCK_HELD%"=="1" call :release_lock

echo [run.bat] Done.
endlocal
exit /b 0

:launch_hidden
rem Start %BOT_LAUNCH_CMD% detached and with no console window.
rem
rem wscript.exe is a GUI-subsystem binary: it allocates no console, and the
rem child it starts inherits SW_HIDE, so nothing is drawn regardless of which
rem terminal host Windows currently defaults to. If wscript or the script is
rem missing we fall back to "start" -- that may flash a window, but a visible
rem bot is strictly better than no bot.
if exist "%~dp0run_hidden.vbs" (
  wscript //B //Nologo "%~dp0run_hidden.vbs" --nowait-env BOT_LAUNCH_CMD
  if not errorlevel 1 exit /b 0
  echo [run.bat] Hidden launch failed; falling back to a visible window.
)
start "Discord Bot" %BOT_LAUNCH_CMD%
exit /b 0

:release_lock
if exist "%START_LOCK_DIR%" rmdir "%START_LOCK_DIR%" >nul 2>nul
exit /b 0
