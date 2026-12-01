# Huấn luyện

| Đường dẫn | Chức năng |
|---|---|
| `run.py` | Chạy cấu hình công bố cho Noise, Rotation, Target smoothing |
| `benchmark.py` | Chạy một cấu hình Numeric HPO V2 |
| `source/src/tabular_workbench/` | Xử lý dữ liệu, HPO, training và đánh giá |
| `source/notebooks/tabular/` | Worker V2, categorical, SAINT và train 50K |
| `source/tools/benchmarks/` | Worker cho các thực nghiệm dùng cấu hình công bố |
| `source/upstream/src/` | Model và thuật toán của tác giả |

Chạy từ **`source_code/`**, dùng môi trường training Python 3.8:

```powershell
uv sync --project training/source --frozen
$trainPython = Join-Path $PWD 'training/source/.venv/Scripts/python.exe'
& $trainPython training/run.py check
```

**Noise / Rotation / Smoothing:** chọn một `cell_id` từ `list`, thay `CELL_ID`:

```powershell
& $trainPython training/run.py list --mechanism noise_features --task 361060 --model rf
& $trainPython training/run.py plan --cell CELL_ID --output .runtime/noise-plan.json
& $trainPython training/run.py prepare --task 361060
& $trainPython training/run.py run --plan .runtime/noise-plan.json --output .runtime/noise-new
```

**Numeric HPO V2:** candidate 0 là default, 1–400 lấy từ registry/sampler đã dùng:

```powershell
& $trainPython training/benchmark.py prepare --task 361060
& $trainPython training/benchmark.py plan --task 361060 --model rf --candidate 1 --output .runtime/hpo-plan.json
& $trainPython training/benchmark.py run --plan .runtime/hpo-plan.json --output .runtime/hpo-new
```

`check`, `list`, `plan` không train; `prepare` chỉ tải dữ liệu; `run` mới huấn luyện.
Neural cần CUDA theo cấu hình. Mỗi fit giữ trần 1.800 giây, không tự retry;
output/cache mới vào `.runtime/`, không ghi đè `results/ours/`. Checkpoint theo fit
đã hoàn tất, không resume optimizer.

Code trong `source/` và README upstream giữ nguyên. CLI không tự replay toàn bộ
queue lịch sử; categorical/SAINT/50K có worker đi kèm. Giới hạn phương pháp ở
[protocol](../configs/protocol.json). Linux dùng `training/source/.venv/bin/python`.
