# W06-B2 Session Log

- Cài Python `3.11.9` (`Python.Python.3.11` qua `winget`), tạo `D:\SGOD\SGOD-B2\.venv-w06-py311` với `torch==2.6.0+cpu`.
- Sửa `w06_experiment_runner.py` để gọi đúng `run_fl_e2e_round()` và `test_w06_class_distribution.py` tương thích cả Python 3.10 & 3.11.
- Đối chiếu `results/w06_b1/manifests/` (`c275129`) khớp 100% `9,777,415` mẫu/kịch bản.
- Chạy `run_bounded_fl_smoke_on_scenario` trên 3 kịch bản core (`iid_K5_seed42`, `label_K5_a0.5_nsiid_seed42`, `time_K5_seed42`), lưu `fl_bridge_smoke.json` và `preliminary_core3_fl_smoke.json` (`PRELIMINARY_NOT_OFFICIAL_ACCEPTANCE`).
- Chạy `test_w06_class_distribution.py` + `test_fl_e2e_w05.py` (**7 passed**) và regression suite (**263 passed**) trên `.venv-w06-py311`.
