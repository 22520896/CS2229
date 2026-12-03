# Huấn luyện

Python 3.8; chạy từ `source_code/`:

```powershell
uv sync --project training --frozen
$trainPython = Join-Path $PWD 'training/.venv/Scripts/python.exe'
```

**Noise / Rotation / Smoothing** — chọn `CELL_ID` từ danh sách:

```powershell
& $trainPython training/mechanisms.py list --mechanism noise_features --task 361060 --model rf
& $trainPython training/mechanisms.py plan --cell CELL_ID --output .runtime/noise-plan.json
& $trainPython training/mechanisms.py prepare --task 361060
& $trainPython training/mechanisms.py run --plan .runtime/noise-plan.json --output .runtime/noise-new
```

**Numeric HPO** — candidate 0 là default; 1–400 dùng sampler đã chạy:

```powershell
& $trainPython training/benchmark.py prepare --task 361060
& $trainPython training/benchmark.py plan --task 361060 --model rf --candidate 1 --output .runtime/hpo-plan.json
& $trainPython training/benchmark.py run --plan .runtime/hpo-plan.json --output .runtime/hpo-new
```

```text
training/
├── mechanisms.py   Noise, Rotation, Smoothing
├── benchmark.py    Benchmark HPO
├── pipeline/       Dữ liệu, cấu hình, huấn luyện và checkpoint
├── workers/        Worker numeric, categorical, SAINT và train 50K
├── support/        Tải đầu vào và định danh thực nghiệm
└── author/         Source tác giả được sử dụng, giữ nguyên code
```

Neural dùng CUDA theo cấu hình. Kết quả mới lưu trong `.runtime/`.
[Protocol và giới hạn](../configs/protocol.json).
