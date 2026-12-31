param(
    [switch]$RunDocker
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:PYTHONPATH = $repoRoot

$logDir = Join-Path $repoRoot "logs\w09_c4"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$pytestLog = Join-Path $logDir "pytest_w09_c4_failures.log"
python -m pytest .\tests\integration\test_w09_c4_failure_flows.py .\tests\integration\test_w09_c2_server_hash_verification.py -v | Tee-Object -FilePath $pytestLog

docker compose -f (Join-Path $repoRoot "infrastructure\compose.w09.yaml") config | Out-Null
Write-Host "COMPOSE_W09_CONFIG: OK"

if ($RunDocker) {
    docker compose -f (Join-Path $repoRoot "infrastructure\compose.w09.yaml") run --rm w09-failure-qa
}
