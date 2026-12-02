# Source code

Python 3.11–3.12. Chạy từ `source_code/`:

```powershell
python -m pip install -r requirements.txt
```

Mở notebook và **Run All** để phân tích CSV đi kèm. Output đã lưu sẵn; không train lại.

| Notebook | Nội dung | Dữ liệu |
|---|---|---|
| [01](notebooks/01_benchmark_hpo.ipynb) | Benchmark HPO | Paper + Ours |
| [02](notebooks/02_target_smoothing.ipynb) | Target smoothing | Paper + Ours |
| [03](notebooks/03_feature_importance.ipynb) | Feature importance | Paper |
| [04](notebooks/04_noise_removal.ipynb) | Noise / feature removal | Paper + Ours Noise |
| [05](notebooks/05_rotation.ipynb) | Rotation | Paper + Ours |
| [06](notebooks/06_search_time.ipynb) | Thời gian tìm siêu tham số | Paper |
| [07](notebooks/07_training_size.ipynb) | Giới hạn train 10K/50K | Paper |
| [08](notebooks/08_per_dataset_results.ipynb) | Kết quả từng dataset | Paper |
| [09](notebooks/09_datasets_hyperparameters.ipynb) | Dataset và siêu tham số | Paper + cấu hình đã dùng |

`results/paper/` chứa dữ liệu tác giả; `results/ours/` chứa kết quả tự train;
`figures/` chứa biểu đồ. Code huấn luyện dùng Python 3.8 riêng:
[training/](training/README.md). Ba cơ chế dùng một cấu hình công bố mỗi điều kiện;
phạm vi và giới hạn nằm trong [protocol](configs/protocol.json).

Nguồn: [paper](https://papers.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html) ·
[repo tác giả](https://github.com/LeoGrin/tabular-benchmark/tree/9d54cf53d9fd3159e367e70a00005f4fcbf2c79d).
