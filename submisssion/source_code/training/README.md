# Training · kết quả Ours

`source/` giữ nguyên code V2, worker mở rộng và model/split/train/evaluate tác giả:
31 file training, 231 file upstream. `run.py` và `benchmark.py` thêm CLI, đường dẫn
và cache. 9 notebook ở `../notebooks/` chỉ phân tích kết quả đã lưu.

Chạy từ **`source_code/`**, dùng môi trường training Python 3.8 riêng:

```powershell
uv sync --project training/source --frozen
$trainPython = Join-Path $PWD 'training/source/.venv/Scripts/python.exe'
& $trainPython training/run.py check
```

Linux dùng `training/source/.venv/bin/python`. `check` đối chiếu source và 899 cấu
hình. `list`/`plan` không train; `prepare` chỉ tải đúng public dataset/version/checksum.
Chỉ `run` mới gọi fit.

**Noise / Rotation / Smoothing:** chọn cell từ `list`, thay `CELL_ID` bên dưới:

```powershell
& $trainPython training/run.py list --mechanism noise_features --task 361060 --model rf
& $trainPython training/run.py plan --cell CELL_ID --output .runtime/noise-plan.json
& $trainPython training/run.py prepare --task 361060
& $trainPython training/run.py run --plan .runtime/noise-plan.json --output .runtime/noise-new
```

Plan giữ nguyên tham số và required seeds. Hỗ trợ RF/GBT/ResNet/FT-Transformer;
neural cần CUDA theo cấu hình, không tự hạ batch hay đổi model.

**Numeric HPO V2:** candidate 0 là default, 1–400 dùng registry/sampler đã chạy:

```powershell
& $trainPython training/benchmark.py prepare --task 361060
& $trainPython training/benchmark.py plan --task 361060 --model rf --candidate 1 --output .runtime/hpo-plan.json
& $trainPython training/benchmark.py run --plan .runtime/hpo-plan.json --output .runtime/hpo-new
```

Auto seeds lấy từ nhánh gốc `n_iter=auto`. Source categorical/SAINT/50K nằm ở
`source/notebooks/tabular/paper_extensions*.py`; CLI trên chỉ chạy Numeric V2.
Model gốc ở `source/upstream/src/`; worker cấu hình công bố ở
`source/tools/benchmarks/published_pilot_worker.py`.

Mỗi fit giữ trần 1.800 giây, không tự retry. Output/cache mới vào `.runtime/`,
không ghi đè `results/ours/`; checkpoint theo fit hoàn tất, không resume optimizer.
Replay toàn bộ CSV lịch sử còn cần output từng seed của kho nghiên cứu; bộ này
không kèm raw input, weights hay toàn bộ logs. Xem [protocol](../configs/protocol.json)
về HPO/cohort, sampler NumPy, train-score V2 và giới hạn input lịch sử.
