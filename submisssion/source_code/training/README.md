# Huấn luyện

Python 3.8; chạy từ `source_code/`:

```powershell
uv sync --project training/source --frozen
$trainPython = Join-Path $PWD 'training/source/.venv/Scripts/python.exe'
```

**Noise / Rotation / Smoothing** — thay `CELL_ID` bằng mã từ `list`:

```powershell
& $trainPython training/run.py list --mechanism noise_features --task 361060 --model rf
& $trainPython training/run.py plan --cell CELL_ID --output .runtime/noise-plan.json
& $trainPython training/run.py prepare --task 361060
& $trainPython training/run.py run --plan .runtime/noise-plan.json --output .runtime/noise-new
```

**Numeric HPO V2** — candidate 0 là default, 1–400 dùng registry/sampler đã chạy:

```powershell
& $trainPython training/benchmark.py prepare --task 361060
& $trainPython training/benchmark.py plan --task 361060 --model rf --candidate 1 --output .runtime/hpo-plan.json
& $trainPython training/benchmark.py run --plan .runtime/hpo-plan.json --output .runtime/hpo-new
```

Code training ở `source/`, model tác giả ở `source/upstream/src/`.
Worker categorical/SAINT/50K ở `source/notebooks/tabular/`.
Neural cần CUDA theo cấu hình; kết quả mới lưu trong `.runtime/`.
[Giới hạn thực nghiệm](../configs/protocol.json).
