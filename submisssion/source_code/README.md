# Source code

Python 3.11–3.12. Tại `source_code/`, cài thư viện rồi mở notebook và **Run All**:

```powershell
python -m pip install -r requirements.txt
```

| Notebook | Nội dung | Dữ liệu |
|---|---|---|
| [01](notebooks/01_benchmark_hpo.ipynb) | Benchmark HPO | Paper + Ours |
| [02](notebooks/02_target_smoothing.ipynb) | Target smoothing | Paper + Ours |
| [03](notebooks/03_feature_importance.ipynb) | Feature importance | Paper |
| [04](notebooks/04_noise_removal.ipynb) | Noise / feature removal | Paper + Ours Noise |
| [05](notebooks/05_rotation.ipynb) | Rotation | Paper + Ours |
| [06](notebooks/06_search_time.ipynb) | Thời gian tìm siêu tham số | Paper |
| [07](notebooks/07_training_size.ipynb) | Train 10K/50K | Paper |
| [08](notebooks/08_per_dataset_results.ipynb) | Kết quả từng dataset | Paper |
| [09](notebooks/09_datasets_hyperparameters.ipynb) | Dataset và siêu tham số | Paper + cấu hình đã dùng |

Notebook có output, đọc CSV trong `results/`, không train mới.
[training/](training/README.md) chứa code huấn luyện; `configs/` chứa tham số và protocol.

```text
source_code/
├── notebooks/   Phân tích và vẽ hình
├── results/
│   ├── paper/   Kết quả tác giả
│   └── ours/    Kết quả tự huấn luyện
├── configs/     Cấu hình và đầu vào
└── training/
    ├── mechanisms.py   Noise, Rotation, Smoothing
    ├── benchmark.py    Benchmark HPO
    ├── pipeline/       Dữ liệu và huấn luyện
    ├── workers/        Thực thi từng fit và phiên
    ├── support/        Tải dữ liệu và định danh case
    └── author/         Code gốc được sử dụng
```

Nguồn: [paper](https://papers.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html) ·
[repo tác giả](https://github.com/LeoGrin/tabular-benchmark/tree/9d54cf53d9fd3159e367e70a00005f4fcbf2c79d).
