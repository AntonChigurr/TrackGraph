param(
    [string]$CMake = "cmake",
    [string]$Generator = "Visual Studio 18 2026",
    [switch]$RunData
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot)
function CheckExit {
    if ($LASTEXITCODE -ne 0) { throw "Command exited $LASTEXITCODE" }
}
& $CMake -S . -B build -G $Generator -A x64
CheckExit
$ctest = Join-Path (Split-Path (Get-Command $CMake).Source) ctest.exe
foreach ($mode in "Debug", "Release") {
    & $CMake --build build --config $mode
    CheckExit
    & $ctest --test-dir build -C $mode --output-on-failure
    CheckExit
}
$env:PYTHONPATH = "python"
.venv\Scripts\python.exe -m unittest discover -s tests/python -v
CheckExit
if ($RunData) {
    .venv\Scripts\python.exe -m trackgraph.data stage
    CheckExit
    .venv\Scripts\python.exe -m trackgraph.data audit
    CheckExit
    .venv\Scripts\python.exe -m trackgraph.experiment --exe build/Release/trackgraph.exe
    CheckExit
}
