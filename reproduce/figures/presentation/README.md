# Hình dùng cho slide

| File | Nội dung |
|---|---|
| [hpo-benchmark.png](hpo-benchmark.png) | Benchmark tự chạy: 4/3/5/12 dataset, bốn trục Y cùng 0.2–1.0, tên model trong plot |
| [mechanisms-paper-vs-ours.png](mechanisms-paper-vs-ours.png) | Rotation, Noise features, Target smoothing; cùng mốc chuẩn hóa tác giả |

Benchmark được xuất từ `demo/data/reproduce_curves.csv`, snapshot 28/11. Đường
chấm là default. Mỗi model dừng tại ngân sách đủ seed thực có; không kéo dài
đường ngắn. Tên model không có tag nhóm trên hình trình bày.

Hình ba cơ chế giữ các nhận xét, bỏ nhãn Figure và các dòng delta theo lựa chọn
trình bày. Ours dùng một cấu hình công bố được chọn bằng validation cho mỗi điều
kiện; Paper tổng hợp các thứ tự HPO. Không tuyên bố hai quy trình hoặc điểm số
tương đương. Các số liệu không thay đổi khi sửa style.

`provenance.json` lưu hash ảnh, các đầu vào và bản style đã xuất. PDF báo cáo
chính vẫn ở `reproduce/report/bao-cao-tai-hien.pdf` với cutoff riêng.
