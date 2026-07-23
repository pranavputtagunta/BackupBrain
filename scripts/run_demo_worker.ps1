param(
    [string]$Host = "0.0.0.0",
    [int]$Port = 8000
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$PythonExe = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

Set-Location $RepoRoot
Write-Host "Starting BackupBrain Vision Worker on http://$Host`:$Port" -ForegroundColor Cyan
& $PythonExe -m uvicorn main:app --host $Host --port $Port