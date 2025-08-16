$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$proj = Join-Path $root ".."
$proj = Resolve-Path $proj
cd $proj
.\.venv\Scripts\Activate.ps1
python -X dev .\orchestrator\responses_bridge.py "Open https://github.com, search 'playwright python example', click the first result, screenshot."
