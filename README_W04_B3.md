# SGOD-P2-W04-B3 — Flower client prototype và local training

Trạng thái: **In Progress**. Artifact cung cấp local client core chạy bằng NumPy và adapter Flower tùy chọn. Mục tiêu là kiểm thử interface local `fit`/`evaluate`/weights, không phải FL run nhiều node hoàn chỉnh.

## Contract tạm thời

- `X`: NumPy `float32`, shape `(N, d)`, mọi giá trị hữu hạn.
- `y`: NumPy `int64`, shape `(N,)`, nhãn trong `[0, num_classes-1]`.
- Weights: `[W, b]`, với `W=(d, C)`, `b=(C,)`, `float32`.
- `schema_version`, `feature_order`, `model_version`, `num_classes`, `client_id` phải đồng nhất trong một FL round.

`d`, mô hình IDS chính thức, binary/multiclass và số client vẫn chờ A1/A2/A3/Mentor. Default prototype dùng linear softmax model `d=18`, `C=2` chỉ để kiểm interface.

## Chạy

```powershell
python -m unittest discover -s tests/w04_b3 -v
python scripts/w04_b3/run_local_demo.py --output-dir outputs/w04_b3/local_demo
```

Flower chưa có trong môi trường hiện tại; adapter chỉ chạy khi cài `flwr`. Không commit raw data, partition `.npy` lớn hoặc checkpoint thật.
