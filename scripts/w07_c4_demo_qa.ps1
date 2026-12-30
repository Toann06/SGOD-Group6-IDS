param(
    [string]$LogDir = "logs/w07_c4",
    [switch]$RestoreC2Outputs = $true
)

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $LogDir "risk_guard") | Out-Null

Write-Host "[1/4] Running W07-A4 pre-demo risk guard..."
python scripts/w07_a4/demo_risk_guard.py --output-dir (Join-Path $LogDir "risk_guard") |
    Tee-Object -FilePath (Join-Path $LogDir "risk_guard.log")

Write-Host "[2/4] Running W07-C2 FL transport & FedAvg benchmark..."
python scripts/w07_c2_fl_benchmark.py --warmup 1 --iterations 2 |
    Tee-Object -FilePath (Join-Path $LogDir "c2_benchmark.log")

if ($RestoreC2Outputs) {
    Write-Host "[2b/4] Restoring tracked outputs/w07_c2_benchmark artifacts..."
    git checkout -- outputs/w07_c2_benchmark
}

Write-Host "[3/4] Running W07 pytest suite..."
pytest tests/w07_a2 tests/w07_a3 tests/w07_a4 tests/w07_b3 tests/test_w7_c1_serialization_bytes.py -q |
    Tee-Object -FilePath (Join-Path $LogDir "pytest_w07.log")

Write-Host "[4/4] Checking SHA256SUMS hygiene (raw bytes vs LF)..."
python -c "import hashlib, pathlib; root=pathlib.Path('.'); sums=root/'results/w07_a2/SHA256SUMS.txt'; lines=[ln.strip() for ln in sums.read_text(encoding='utf-8').splitlines() if ln.strip()]; ok=0; bad=0; [((ok:=ok+1) if hashlib.sha256((root/rel).read_bytes()).hexdigest()==h else (bad:=bad+1, print('MISMATCH', rel))) for h,rel in (ln.split('  ',1) for ln in lines)]; print(f'W07_A2_SHA256SUMS: ok={ok} mismatch={bad}')" |
    Tee-Object -FilePath (Join-Path $LogDir "sha256_check.log")
