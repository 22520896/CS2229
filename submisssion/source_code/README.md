# Source code · CS2229

Python 3.11–3.12: `python -m pip install -r requirements.txt`, rồi mở notebook và
**Run All**. Cả 9 notebook có output sẵn, chạy offline từ CSV đi kèm.

| Notebook | Nội dung | Nguồn |
|---|---|---|
| 01 | Benchmark HPO | Paper + Ours |
| 02 | Target smoothing | Paper + Ours |
| 03 | Feature importance | Paper |
| 04 | Noise / removal | Paper + Ours Noise |
| 05 | Rotation, cả trước/sau bỏ 50% feature | Paper + Ours |
| 06 | Thời gian tìm tham số | Paper |
| 07 | Giới hạn train 10K/50K | Paper |
| 08 | Kết quả từng dataset | Paper |
| 09 | Dataset và không gian siêu tham số | Paper + cấu hình đã dùng |

- `results/paper/`: 6 CSV nguồn nén và 2 bảng danh mục dùng chung.
- `results/ours/`: kết quả tự train V2 + mở rộng, cùng các bảng so sánh.
- `figures/`: hình xuất từ notebook và hình trình bày đã chốt.
- `configs/`: tham số, protocol và nguồn đầu vào.
- [training/](training/README.md): code huấn luyện, môi trường Python 3.8 riêng.

Run All chỉ tính lại phân tích/vẽ. Dữ liệu và kết quả được kiểm với bảng đã lưu
ở tolerance 1e-12. Ours dùng ngân sách/cohort thực có; ba cơ chế dùng một cấu hình
công bố mỗi điều kiện, không replay toàn bộ HPO. Giới hạn chi tiết ở
[protocol](configs/protocol.json); chưa khẳng định input/split lịch sử trùng tác giả.

Nguồn: [paper NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html) ·
[repo tác giả](https://github.com/LeoGrin/tabular-benchmark/tree/9d54cf53d9fd3159e367e70a00005f4fcbf2c79d).
