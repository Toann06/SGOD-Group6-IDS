# W06-B2 Next Action

1. **DỪNG chạy full-scale theo giao thức cũ** và giữ lượt chạy `iid_K5_seed42` s42 ban đầu làm **bằng chứng chẩn đoán (diagnostic evidence)**. Nếu **Option 4** được phê duyệt, **toàn bộ 9 lượt chạy full-scale chính thức** (`3 kịch bản core × 3 seeds 42/43/44`) phải chạy lại thống nhất theo cùng giao thức Option 4 sửa đổi.
2. **Hai cổng phê duyệt tách biệt hoàn toàn:**
   - **Cổng 1 — Duyệt Option 4 (hoặc Option 5/6/3):** chờ **Leader (`@Anh19205`), A1, A2, B1**. Option 4 đạt `val_macro_f1 = 0.9938` (r2), giữ nguyên 100% membership B1 (`n_k`, 5 lớp) và `CNN 23f`, giảm raw RAM xuống `~1.21 GiB`, nhưng dùng lịch sử 15 frame trước trong `TRAIN` bus dùng chung và cần sửa `scripts/w06_run_fl_rounds.py` / `src/integration/fl_e2e_bridge.py`.
   - **Cổng 2 — Mở khóa `--final-test` (độc lập):** giữ **`LOCKED`** cho tới sau khi hoàn tất 9 lượt chạy full-scale chính thức (`smoke=false`), freeze config và chốt checkpoint cuối cùng.
3. **Sửa nhỏ telemetry cho lần chạy sau (tùy chọn):** đọc RSS/PeakWorkingSet của tiến trình con Python thực tế thay vì PID stub launcher `.venv\Scripts\python.exe`.
4. **Giữ `--final-test` LOCKED**, giữ nguyên 12 scaled runs, `w07`, `w08`, `w06-cnn-integration` và repo gốc.
5. **Upstream:** nhắc `@Anh19205` review PR `#50` (`e770883`) và đồng bộ PR `#61` (`aaf4ba1`) với `origin/main` (`b4beb12`).
