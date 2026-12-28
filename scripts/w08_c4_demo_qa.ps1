param(
    [string]$LogDir = "logs/w08_c4"
)

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

Write-Host "[1/3] Checking W08-A2 SHA256SUMS hygiene (raw bytes)..."
python -c "import hashlib, pathlib; root=pathlib.Path('.'); sums=root/'results/w08_a2/SHA256SUMS.txt'; lines=[ln.strip() for ln in sums.read_text(encoding='utf-8').splitlines() if ln.strip()]; ok=0; bad=0; [((ok:=ok+1) if hashlib.sha256((root/rel).read_bytes()).hexdigest()==h else (bad:=bad+1, print('MISMATCH', rel))) for h,rel in (ln.split('  ',1) for ln in lines)]; print(f'W08_A2_SHA256SUMS: ok={ok} mismatch={bad}')" |
    Tee-Object -FilePath (Join-Path $LogDir "sha256_check.log")

Write-Host "[2/3] Running W08 pytest suite..."
pytest tests/federated/test_w08_canonical_serialization.py tests/w08_a2 tests/w08_a3 tests/w08_b1 tests/test_w8_c1_demo.py -q |
    Tee-Object -FilePath (Join-Path $LogDir "pytest_w08.log")

Write-Host "[3/3] Checking W08-B1 capture_fl verify encoding under UTF-8..."
$env:PYTHONIOENCODING = "utf-8"
pytest tests/w08_b1/test_capture_fl.py -q |
    Tee-Object -FilePath (Join-Path $LogDir "b1_capture_utf8.log")
