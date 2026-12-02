# Demo local

Python 3.11–3.12. Chạy từ thư mục `submisssion/demo/`:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.ps1 -Python .venv\Scripts\python.exe
```

Mở http://127.0.0.1:8503/.

| Trang | Chức năng |
|---|---|
| Demo tương tác | Benchmark Paper/Reproduce, smoothing, noise/removal, rotation |
| Kết quả tự chạy | So sánh Paper/Ours, xem từng dataset và xuất CSV |
| Tiến độ theo paper | Số trường hợp đã chạy và ngân sách HPO |

Chọn dataset/model → **Tải dataset** → **Chuẩn bị dữ liệu** → **Chạy demo**.
Demo dùng mẫu nhỏ trên CPU, không cộng vào tiến độ tái hiện paper.
Benchmark và kết quả đã lưu xem offline; dataset cho demo tương tác cần tải lần đầu.

Nguồn demo: [LoylP/tabular-trees](https://github.com/LoylP/tabular-trees/tree/e9fce1eba2fb498b9571b33a331832a3eef63626).
