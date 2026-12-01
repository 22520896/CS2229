# Demo local

Python 3.11–3.12; chạy lệnh từ thư mục `submisssion/demo/`:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.ps1 -Python .venv\Scripts\python.exe
```

Mở http://127.0.0.1:8503/; đổi cổng bằng `-Port 8504`. Đóng bằng Ctrl+C.
Linux/macOS: `python -m streamlit run demo/app.py --server.address 127.0.0.1 --server.port 8503 --browser.gatherUsageStats false`.

- **Demo tương tác:** Benchmark Paper/Reproduce, smoothing, noise/removal, rotation.
  Chọn dataset/model ở sidebar; tải và chuẩn bị dữ liệu, rồi Chạy demo.
- **Kết quả tự chạy:** Paper/Ours, từng dataset, normalized/raw accuracy và xuất CSV.
- **Tiến độ theo paper:** phạm vi đã chạy và ngân sách HPO, với mẫu số riêng.

Benchmark và kết quả đã lưu xem offline. Dataset cho live demo tải từ nguồn công
khai khi bấm Tải dataset, cache tại `.cache/demo-live/`; bộ nộp không kèm input thô.
Chỉ Chạy demo mới fit mẫu nhỏ trên CPU, không chạy benchmark/Kaggle. Live demo là
minh họa, không cộng tiến độ paper. Các link tài liệu mở bản GitHub của dự án.

Code gốc [LoylP/tabular-trees](https://github.com/LoylP/tabular-trees/tree/e9fce1eba2fb498b9571b33a331832a3eef63626)
được giữ trong `demo/upstream/`. Manifest/CSV nhỏ kèm theo là dữ liệu web cần đọc
và kiểm tra; không xóa chúng. `requirements-lock.txt` ghi môi trường đã kiểm tra.
