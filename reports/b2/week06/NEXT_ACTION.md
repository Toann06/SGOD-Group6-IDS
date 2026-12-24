# W06-B2 Next Action

1. **Duyệt & publish cập nhật PR `#50` (tùy chọn của user):** Review các file nhẹ vừa cập nhật trong `results/federated/week06/cnn_scaled/`, `docs/federated/README_W06_B2.md` và `reports/b2/week06/` (chưa stage/commit/push).
2. **Xin B1 (`@hiep018`) bản FULL-SCALE của `label_K5_a0.5_seed42`:** 20 file export (`client_0..4/train/{X.npy,y.npy,metadata.csv,report.json}`). Bản **scaled** của kịch bản này đã xong (`W06_scaled_subsample_data.zip`, `SHA256 85/85 OK`).
3. **Kế hoạch chạy full-scale:** Giải phóng RAM lên `>= 6–8 GiB` trống (hiện `~2.78 GiB` so với `~4.3–5.3 GiB` peak RSS ước tính) hoặc chuyển sang Colab/GPU; tắt `--eval-clients` (lưu ý chỉ bỏ cột `local_val_*`, không đổi training/RNG/`best_round`); dự trù `~10.74h` (10r) đến `~53.71h` (50r) CPU cho 9 runs.
4. **Hoàn thiện metrics chính thức (nếu yêu cầu):** Bổ sung evaluator xuất predicted probabilities để tính `attack_roc_auc` và `attack_average_precision`, và chỉ chạy `--final-test` 1 lần sau khi chốt checkpoint cuối cùng.
5. **Upstream PR `#61` (`aaf4ba1`):** Nhắc `@Anh19205` đồng bộ nhánh PR `#61` với `origin/main` (`b8499af`, PR `#62`) trước khi merge để tránh mất file C2.
