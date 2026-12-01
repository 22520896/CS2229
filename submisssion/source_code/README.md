# Source code

| Thư mục | Nội dung |
|---|---|
| [notebooks/](notebooks/) | 9 notebook phân tích và vẽ biểu đồ, có output |
| [training/](training/README.md) | Code huấn luyện, worker và hướng dẫn chạy |
| [configs/](configs/) | Tham số, dữ liệu đầu vào và protocol |
| [results/paper/](results/paper/) | 6 CSV nguồn nén và 2 bảng dataset/siêu tham số |
| [results/ours/](results/ours/) | Kết quả tự huấn luyện và bảng so sánh |
| [figures/](figures/) | Biểu đồ của notebook và slides |

**Chạy notebook:** từ `source_code/`, dùng Python 3.11–3.12:

```powershell
python -m pip install -r requirements.txt
```

Mở notebook bằng VS Code/Jupyter và **Run All**. Dữ liệu đi kèm đủ để phân tích
offline; Run All không huấn luyện model.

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

Training dùng môi trường Python 3.8 riêng: xem [hướng dẫn](training/README.md).
Ours dùng ngân sách và tập dataset đã thực hiện; ba cơ chế dùng một cấu hình công
bố mỗi điều kiện. Các giới hạn so với paper nằm trong [protocol](configs/protocol.json).

Nguồn: [paper](https://papers.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html) ·
[repo tác giả](https://github.com/LeoGrin/tabular-benchmark/tree/9d54cf53d9fd3159e367e70a00005f4fcbf2c79d).
