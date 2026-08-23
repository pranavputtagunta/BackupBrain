param(
    [switch]$Headless
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$PythonExe = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

Set-Location $RepoRoot
Write-Host "Starting BackupBrain glasses emulator" -ForegroundColor Cyan

if ($Headless) {
    & $PythonExe ar_glasses_firmware\emulator.py --headless
} else {
    & $PythonExe ar_glasses_firmware\emulator.py
}