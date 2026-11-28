# Downloads the llama.cpp archives this machine needs into the data directory.
# Internet is used only while this script runs. The default tag is b12359.
param(
    [string]$Tag = "b12359",
    [string]$DataDir = "",
    [string]$Backend = "auto",
    [string]$CudaBuild = "auto"
)
$ErrorActionPreference = "Stop"
$cli = @("runtimes", "fetch", "--release", $Tag, "--backend", $Backend, "--cuda-build", $CudaBuild)
if ($DataDir) {
    $cli += @("--data-dir", $DataDir)
}
$fastagg = Get-Command fastagg -ErrorAction SilentlyContinue
if ($fastagg) {
    & fastagg @cli
    exit $LASTEXITCODE
}
$repo = Split-Path -Parent $PSScriptRoot
Push-Location $repo
try {
    python -m fast_aggregation @cli
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
