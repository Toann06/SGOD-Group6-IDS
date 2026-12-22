"""W08-B1: kiểm tra chất lượng test bằng đột biến — cố ý phá logic băm/kiểm tra, test PHẢI fail. Chạy trên bản sao tạm, không đụng repo."""
import shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = "src/w08_b1/hash_metadata.py"
orig = (ROOT / SRC).read_text(encoding="utf-8")
J = 'ensure_ascii=False, allow_nan=False)\n    except (ValueError'
muts = {
 "sort_keys tắt": ('sort_keys=True, separators=(",", ":"), ' + J, 'sort_keys=False, separators=(",", ":"), ' + J),
 "ensure_ascii bật": (J, J.replace("ensure_ascii=False", "ensure_ascii=True")),
 "cho phép NaN": (J, J.replace("allow_nan=False", "allow_nan=True")),
 "bool được coi là int": ("return isinstance(v, int) and not isinstance(v, bool)", "return isinstance(v, int)"),
 "bỏ kiểm tra metadata_hash": ('if "metadata_hash" in meta and meta["metadata_hash"] != digest:\n        return METADATA_MISMATCH', "if False:\n        return METADATA_MISMATCH"),
 "bỏ kiểm tra nonce": ('if owner is not None and owner != meta["update_id"]:\n        return NONCE_REUSED', "if False:\n        return NONCE_REUSED"),
 "bỏ so khớp weights_hash": ('if rec["weights_hash"] != recomputed_weights_hash:\n        return INVALID', "if False:\n        return INVALID"),
 "round_id >= 0": ('g("round_id") >= 1', 'g("round_id") >= 0'),
 "băm mọi trường": ("return {k: meta[k] for k in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS) if k in meta}", "return {k: v for k, v in meta.items()}"),
 "bỏ kiểm tra round": ('if meta["round_id"] != expected_round:\n        return ROUND_MISMATCH', "if False:\n        return ROUND_MISMATCH"),
 "bỏ kiểm tra trùng update": ("return VALID if same else DUPLICATE_UPDATE", "return VALID"),
 "so cai khong tu tinh hash": ("dict(meta, metadata_hash=compute_metadata_hash(meta))", "dict({'metadata_hash': None}, **meta)"),
 "match thay cho fullmatch": ("_HEX64.fullmatch(g(f))", "_HEX64.match(g(f))"),
 "khong kiem tra ngay gio that": ('datetime.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S")', "pass"),
}
tmp = Path(tempfile.mkdtemp())
for d in ("src", "tests/w08_b1", "results", "outputs", "checkpoints", "models"):
    if (ROOT / d).exists():
        shutil.copytree(ROOT / d, tmp / d, ignore=shutil.ignore_patterns("__pycache__", "*.npy"))
for f in ("pytest.ini", "tests/__init__.py"):
    if (ROOT / f).exists():
        (tmp / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy(ROOT / f, tmp / f)
killed = 0
for name, (old, new) in muts.items():
    assert old in orig, f"mẫu thay thế không còn khớp: {name}"
    (tmp / SRC).write_text(orig.replace(old, new, 1), encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/w08_b1", "-q", "-x", "-p", "no:cacheprovider"], cwd=tmp, capture_output=True, text=True)
    dead = r.returncode != 0
    killed += dead
    print(("PHÁT HIỆN  " if dead else "BỎ SÓT     ") + name)
print(f"{killed}/{len(muts)} đột biến bị test phát hiện")
shutil.rmtree(tmp, ignore_errors=True)
sys.exit(0 if killed == len(muts) else 1)
