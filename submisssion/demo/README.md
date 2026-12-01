# Demo local

Python 3.11–3.12. Chạy từ thư mục `submisssion/demo/`:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.ps1 -Python .venv\Scripts\python.exe
```

Mở http://127.0.0.1:8503/. Đổi cổng bằng `-Port 8504`; dừng bằng Ctrl+C.

| Trang | Chức năng |
|---|---|
| Demo tương tác | Benchmark Paper/Reproduce, smoothing, noise/removal, rotation |
| Kết quả tự chạy | So sánh Paper/Ours, xem từng dataset và xuất CSV |
| Tiến độ theo paper | Số trường hợp đã chạy và ngân sách HPO |

Với demo tương tác: chọn dataset/model ở sidebar, **Tải dataset**, **Chuẩn bị dữ
liệu**, rồi **Chạy demo**. Dữ liệu live tải từ nguồn công khai; Benchmark và kết
quả đã lưu xem được offline. Live demo huấn luyện mẫu nhỏ trên CPU, không cộng
vào tiến độ tái hiện paper.

`demo/` chứa code web; `src/` chứa hàm phân tích; `figures/`, `reproduce/`,
`evidence/` chứa dữ liệu và cấu hình web sử dụng. `requirements-lock.txt` ghi
phiên bản môi trường đã kiểm tra. Code gốc ở `demo/upstream/`:
[LoylP/tabular-trees](https://github.com/LoylP/tabular-trees/tree/e9fce1eba2fb498b9571b33a331832a3eef63626).

Linux/macOS: `python -m streamlit run demo/app.py --server.address 127.0.0.1 --server.port 8503 --browser.gatherUsageStats false`.
