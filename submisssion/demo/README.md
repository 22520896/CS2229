# Demo

Python 3.11–3.12. Chạy từ `submisssion/demo/`:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.ps1 -Python .venv\Scripts\python.exe
```

Mở http://127.0.0.1:8503/.

```text
app/
├── app.py    Khởi chạy web
├── web/      Benchmark, kết quả, thí nghiệm tương tác và tiến độ
├── data/     Kết quả Paper/Ours, cấu hình và bảng tham chiếu
└── core/     Lõi model và phép biến đổi gốc
```

- **Demo tương tác:** Benchmark, smoothing, noise/removal, rotation.
- **Kết quả tự chạy:** so sánh Paper/Ours, từng dataset, xuất CSV.
- **Tiến độ theo paper:** số trường hợp đã chạy và ngân sách HPO.

Chọn dataset/model → **Tải dataset** → **Chuẩn bị dữ liệu** → **Chạy demo**.
Demo tương tác dùng CPU và cần tải dataset lần đầu; kết quả đã lưu xem offline.

Nguồn: [LoylP/tabular-trees](https://github.com/LoylP/tabular-trees/tree/e9fce1eba2fb498b9571b33a331832a3eef63626).
