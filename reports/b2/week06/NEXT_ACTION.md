# W06-B2 Next Action & Full-Scale Execution Plan

1. **Chờ B1 (Nguyễn Thế Hiệp) bàn giao `label_K5_a0.5_seed42` full-scale tối nay (24/12/2026)** — không hỏi lại và không tự export lại cục bộ. Khi nhận được, chỉ kiểm tra SHA-256/manifest rồi giải nén vào `<FULL_EXPORT_ROOT>/label_K5_a0.5_seed42`.
2. **Chọn phương án chạy 9 runs full-scale (3 kịch bản core × seeds `42, 43, 44`, pinned `aaf4ba10384a59857b82894067fb30cb34245bef`, `configs/w06/experiment_config_w06.json` `w06-1.0.0-proposed`):**
   - **Phương án A — Local CPU (không cần upload):** chỉ chạy sau khi giải phóng RAM lên `>= 6–8 GiB` trống (hiện `2.68–3.33 GiB`), `DISK_D_FREE=69.76 GiB` đủ dùng. 12 cores CPU, ước tính `~429.7s/round` (tắt `--eval-clients`) → **`1.19h/run` (10r) / `5.97h/run` (50r)**, **`10.74–53.71h` cho 9 runs**.
   - **Phương án B — Google Colab (khắc phục RAM ngay):** upload **`~410–420 MiB`** nén (`B1_train_iid.zip` `123.14 MiB`, `train_label_a0.5_nsiid.zip` `122.20 MiB`, `B1_val_test.zip` `42.20 MiB`, + ZIP `label_K5_a0.5_seed42` tối nay), giải nén **`~4.53 GiB`**. Lưu ý: **code `aaf4ba1` hiện 100% CPU-only** (không có `.to(device)`/`num_workers`) nên Colab GPU không tự tăng tốc nếu chưa có phê duyệt vá upstream; giới hạn session free (~12h max, disconnect khi idle) nên chạy từng run một và đồng bộ `<RUN_OUT_DIR>` sang Google Drive sau mỗi run.
3. **Lệnh chạy từng run & resume ở mức run (chưa thực thi):**
   ```powershell
   # Bỏ qua nếu đã có <RUN_OUT_DIR>\best_round.json (runner KHÔNG có mid-run resume)
   if (!(Test-Path "<FULL_OUT_DIR>\<SCENARIO>_s<SEED>\best_round.json")) {
     <PYTHON_311> -u scripts/w06_run_fl_rounds.py `
       --scenario <SCENARIO> `
       --export-root <FULL_EXPORT_ROOT> `
       --checkpoint checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt `
       --seed <42|43|44> --rounds 50 --early-stopping-patience 5 `
       --local-epochs 1 --batch-size 512 --learning-rate 0.001 --min-fit-clients 2 `
       --out-dir <FULL_OUT_DIR>\<SCENARIO>_s<SEED>
   }
   ```
   *(Tắt `--eval-clients` chỉ bỏ cột `local_val_*`, không đổi training/FedAvg/RNG/`best_round`; KHÔNG bật `--scaled-subsample`.)*
4. **Final-test (`--final-test`):** Giữ **LOCKED** tới khi chốt checkpoint chính thức (`smoke=false`) và freeze config; chỉ chạy 1 lần duy nhất.
5. **Upstream:** Nhắc `@Anh19205` review PR `#50` và đồng bộ PR `#61` (`aaf4ba1`) với `origin/main` (`b8499af`).
