# SGOD-P3-W09-A3 — Before-After Metrics (`feature/P3-W09-A3-before-after-metrics`)

- **Phiên bản bàn giao** `v1.2.1`
- **Task / Requirement:** `SGOD-P3-W09-A3` (`REQ-09`)
- **Owner:** `A3` — Nguyễn Thị Trúc Ngân (`@trucngan1612`)
- **Reviewer đề xuất:** `A2` — Trương Trọng Tấn (`@trongtan0079`, `SGOD-P3-W09-A2`)
- **Nhánh làm việc:** `feature/P3-W09-A3-before-after-metrics` (đã đối chiếu tương thích trên `origin/main` `ad56598`)
- **Trạng thái:** `IMPLEMENTATION_COMPLETE_PENDING_A2_REVIEW_AND_MENTOR_THRESHOLDS`

---

## 1. Cấu trúc Namespace Độc quyền (`W09-A3`)

- `src/w09_a3/__init__.py` — Xuất API công khai cho bộ tính Before-After Metrics.
- `src/w09_a3/before_after_metrics.py` — Bộ nạp kiểm định fail-closed CSV/JSON/JSONL từ `W09-A2`, kiểm tra tính tương đồng (`ComparabilityError`), tính Trục 1 (Within-Round), Trục 2 (Counterfactual Defense Rescue) và KPI sự kiện verify kế thừa từ `src/w08_a3/security_metrics.py`.
- `src/w09_a3/visualization.py` — Sinh 3 biểu đồ PNG (`fig1`, `fig2`, `fig3`) phản ánh dữ liệu thực tế không nội suy.
- `src/w09_a3/reporting.py` — Xuất CSV, JSON, báo cáo Markdown `W09_A3_BEFORE_AFTER_ANALYSIS.md` và `SHA256SUMS.txt`.
- `scripts/w09_a3/run_w09_a3_before_after.py` — CLI entry point với `--w09-a2-root`, `--out-root` và `--refresh-checksums-only`.
- `tests/w09_a3/test_w09_a3_before_after_metrics.py` — Bộ kiểm thử đơn vị, biên, chia cho 0, bất khả tái tạo, kiểm tra tính toàn vẹn `SHA256SUMS.txt`.
- `docs/w09_a3/` & `reports/a3/week09/` — Hồ sơ đặc tả, báo cáo triển khai, phân tích Before–After, báo cáo test, chứng cứ và checklist cho Reviewer.
- `results/w09_a3/` — Bảng CSV, JSON tổng hợp, 3 ảnh PNG và `SHA256SUMS.txt`.

---

## 2. Hướng dẫn chạy và tái lập

```powershell
# 1. Chạy từ thư mục gốc repository (trỏ --w09-a2-root tới thư mục chứa results/w09_a2/, hoặc . khi đã ghép nhánh A2)
python scripts/w09_a3/run_w09_a3_before_after.py --w09-a2-root <path_to_w09_a2_root> --out-root .

# 2. Chỉ làm mới manifest SHA-256 sau khi cập nhật tài liệu
python scripts/w09_a3/run_w09_a3_before_after.py --out-root . --refresh-checksums-only

# 3. Chạy kiểm thử và kiểm tra tĩnh
python -B -m pytest -p no:cacheprovider -v tests/w09_a3
ruff check --target-version py310 src/w09_a3 scripts/w09_a3 tests/w09_a3
```

### Mã thoát (Exit Codes) của CLI
- `0`: Hoàn thành pipeline hoặc cập nhật `SHA256SUMS.txt` thành công.
- `2`: Thiếu tệp bắt buộc khi làm mới manifest hoặc thiếu hiện vật đầu vào `results/w09_a2/*` (`PENDING_UPSTREAM_DEPENDENCY`, không tự tạo dữ liệu giả).
- `3`: Lỗi schema, giá trị `NaN/Inf`, lệch số liệu CSV–JSON–JSONL, hoặc vi phạm cổng tương đồng.

---

## 3. Lưu ý phụ thuộc & Giới hạn hiện tại
- `W09-A2` đã có dữ liệu thật (`28` lượt, `92` sự kiện verify) trên nhánh `feature/P3-W09-A2-tampered-fl-run` (commit `70120c5`), hiện chưa merge lên `origin/main` (`ad56598`), nên CLI nhận `--w09-a2-root` để đọc độc lập mà không sao chép tệp của A2 vào nhánh A3.
- `SEC-M05` Overhead trực tuyến (`CFG-B vs CFG-A`) giữ trạng thái `PENDING_CFG_B_ONLINE_TELEMETRY` do `W09-A2` chạy offline 1 vòng (`marked_local_mock_v2`).
- Ngưỡng nghiệm thu chính thức `PASS/FAIL` giữ trạng thái `PENDING_MENTOR`.

## 4. Kiểm tra gói v1.2.1

Trong bản bàn giao, `DELIVERY_PATHS` liệt kê 23 tệp ngoài manifest. Với thư mục xuất riêng chỉ chứa kết quả, `GENERATED_PATHS` gồm hai CSV, một JSON, một Markdown và ba ảnh đúng tên. Cờ `--refresh-checksums-only` trả về `2` khi thiếu tệp bắt buộc và giữ nguyên manifest cũ. Kiểm tra SHA-256 trước khi làm mới để tránh ghi nhận thay đổi ngoài ý muốn.
