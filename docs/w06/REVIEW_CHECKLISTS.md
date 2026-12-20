# Checklist reviewer (tích khi xong; ghi sai lệch/ blocker vào PR)

## B1 review B2 (class distribution, IID/Non-IID)
- [ ] `w06_verify_export.py` ra ALL OK cho từng kịch bản dùng
- [ ] `class_distribution_per_node.csv` khớp `client_summary.csv` (n_k và 5 lớp)
- [ ] Mọi run IID/Non-IID cùng seed, cùng config, cùng val/test toàn cục
- [ ] Số liệu mock/smoke được gắn nhãn, không lẫn vào bảng chính
- [ ] Giới hạn và blocker nêu rõ (xem README_START_HERE mục 6–7)

## C2 review B3 (nhiều round, metrics client/round)
- [ ] `run_config.json` có git commit, hash checkpoint, `smoke=false` cho số chính thức
- [ ] `num_samples` mỗi client = n_k trong `expected_num_samples.json` (khi không giới hạn batch)
- [ ] `accepted=1` mọi client mọi round; `weights_sha256` được C2 xác minh; hash global đổi sau mỗi round hoàn tất
- [ ] Round 0 = checkpoint khởi tạo; best_round chọn theo macro-F1 (hòa: val_loss); early stopping patience 5
- [ ] Test chỉ chạy 1 lần (`final_test.json`) sau khi chốt checkpoint
- [ ] Tái lập: chạy lại cùng seed cho cùng `val_macro_f1` (sai lệch nhỏ do torch CPU thì ghi nhận)

## Xác nhận Docker (người có Docker)
- [ ] `bash scripts/w06_docker_smoke.sh` in `DOCKER SMOKE OK`
- [ ] Ghi phiên bản Docker/OS và kết quả 4 số macro-F1 round 0–3 vào PR

## Mốc
22/12 chốt experiment config (A3 xác nhận mục "mở" trong config) · 24/12 chạy hoàn chỉnh.
