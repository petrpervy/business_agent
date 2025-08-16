# Launch Operator, Orchestrator, Telegram in separate PowerShell windows
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$proj = Join-Path $root ".."
$proj = Resolve-Path $proj

# Operator
Start-Process powershell -ArgumentList "-NoExit -Command `"cd '$proj'; python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install --upgrade pip; pip install -r requirements.txt; playwright install; python -X dev .\hands\local_operator.py`""

# Orchestrator
Start-Process powershell -ArgumentList "-NoExit -Command `"cd '$proj'; .\.venv\Scripts\Activate.ps1; python -X dev .\orchestrator\responses_bridge.py`""

# Telegram
Start-Process powershell -ArgumentList "-NoExit -Command `"cd '$proj'; .\.venv\Scripts\Activate.ps1; python -X dev .\gateways\telegram_bot.py`""
