# Demo local

Cải tiến từ [LoylP/tabular-trees](https://github.com/LoylP/tabular-trees/tree/e9fce1eba2fb498b9571b33a331832a3eef63626).
Giữ Streamlit/Plotly và màu model; bổ sung kết quả tự chạy và phạm vi paper.

## Chạy

Python 3.11–3.12; CPU đủ. Từ thư mục repository:

```powershell
python -m venv .venv-demo
.venv-demo\Scripts\python.exe -m pip install -r demo/requirements.txt
.\demo\run.ps1 -Python .venv-demo\Scripts\python.exe
```

Mở http://127.0.0.1:8503/. `-Port 8504` để đổi cổng.
`requirements-lock.txt` lưu môi trường đã kiểm tra. Chỉ bind localhost, không telemetry.

## Ba trang

**Demo tương tác** có bốn chức năng:

| Module | Thao tác |
| --- | --- |
| Benchmark | Chọn Paper/Reproduce; tự đọc CSV nguồn đã kiểm chứng. Nhóm Tất cả hiển thị 2×2 hoặc chọn một nhóm riêng; chọn model, xuất CSV. Không nhập đường dẫn/upload hoặc bấm đọc file. |
| Target smoothing | Chọn nhiều hệ số và covariance thường/robust để so cùng plot; xem tỷ lệ nhãn train đổi. |
| Noise / removal | Chọn nhiều tỷ lệ thêm/bỏ; nhánh giữ lại và bị loại đều chạy các model đang chọn. |
| Rotation | Chọn giữ toàn bộ / bỏ 50% feature hoặc cả hai; cùng plot, split và seed. |

Nhãn Benchmark theo bố cục Figure1: tiêu đề nhóm feature ở đầu mỗi hàng,
Classification/Regression và số dataset thực tế ở từng ô; không ghi trần iteration.

Dataset, target, số mẫu train/test, seed và model nằm trong **Dữ liệu demo** ở sidebar.
Dataset công khai tải từ mirror Hugging Face được bản gốc sử dụng; cache tại
`.cache/demo-live/`. Nhấn **Tải dataset** nếu chưa có, rồi **Chuẩn bị dữ liệu**.
Ba dataset **electricity, MagicTelescope, bank-marketing** đã được chuẩn bị trên máy này;
danh sách đưa các dataset có cache lên đầu, đánh dấu **🟢 Có sẵn**. Các máy clone mới
vẫn cần tải; trạng thái được xác định từ file thực tế, không gán cứng.
Model chỉ train sau khi bấm **Chạy demo**. Một action,
một luồng CPU; giới hạn RAM và kích thước tải bảo vệ máy local. Không chạy Kaggle.

Live demo dùng đúng lõi RF/GBT/MLP scikit-learn của repo tham khảo, giữ MLP 4×256,
200 epoch tối đa và early stopping. Đây là minh họa mẫu nhỏ, không HPO; không được
coi là train lại ResNet/FT-Transformer hoặc là tái hiện đầy đủ paper. Cấu hình live
không thay đổi các kết quả V2 đã lưu.

Nhánh **Feature đã bỏ** mở rộng từ GBT sang các model người dùng chọn, dùng cùng
RF ranking/split/seed và hàm fit gốc. Tỷ lệ0 không có feature bị bỏ nên không tạo
điểm cho nhánh này. Đây là mở rộng demo, không cộng vào tiến độ paper.
Tên đường có tag nhỏ **Tree-based** màu xám đậm và **DNN** màu nâu đậm; màu model
giữ nguyên. Tag áp dụng cho live demo, Benchmark và kết quả tự chạy; CSV vẫn giữ
tên model gốc. Chọn/bỏ đường trong legend hoạt động như trước.

**Kết quả tự chạy** tập trung Rotation, Noise features và Target smoothing.
Chọn tổng hợp/từng dataset, normalized Paper/Ours hoặc accuracy thô, ẩn/hiện model.
Đường liền là Paper; đứt là Ours. Có CSV, chi tiết validation/test/seed, JSON cấu hình
và link notebook. Confusion matrix chỉ hiện ở ba mẫu RF/Electricity có numeric evidence.
Benchmark Reproduce đọc `demo/data/reproduce_curves.csv` từ kết quả tự chạy đã audit,
snapshot28/11; giữ bốn cohort chung4/3/5/12dataset. Mặc định **Theo từng model**:
mỗi đường dừng tại số cấu hình đủ seed tối thiểu của model trên cohort đó; numeric
tree382–400lượt, neural82–102lượt, SAINT2–3lượt. **Cân bằng giữa các model** lấy đúng
prefix chung2/3/29/23lượt; không đệm hay ngoại suy. Bảng trong “Số liệu & nguồn”
ghi ngân sách từng model. Đổi bộ lọc chỉ chọn hàng CSV, không train/tổng hợp lại.
Paper giữ source `figures/figure_01.csv` riêng; hai nguồn không overlay. Lưới 2×2
dùng legend model chung; trục log hiển thị số đầy đủ, đường chấm là default.
`evidence/v2_benchmark.csv` và mọi output/PDF cũ được giữ nguyên. Reproduce có
manifest riêng; thiếu dữ liệu mới không làm thay đổi đường Paper hoặc tiến độ.
Feature removal đại diện vẫn được lưu, không gắn nhãn full-paper.

**Tiến độ theo paper** có hai cột tách biệt, áp dụng cho bảng thực nghiệm và danh mục Figure:

Bảng giữ format cũ, thêm năm hàng con ngay dưới Figure1: numeric/categorical
Tree-based và DNN, HGBT riêng. Cột % dùng số cặp gốc của Figure1 ×400; cột
**Đã thực hiện** ghi cả `đã đủ / mục tiêu (% catalog)` như PDF. Numeric catalog
33thiết lập khác35thiết lập Figure1: cây98,63% theo catalog tương ứng khoảng93,00%
ngân sách nguồn. Categorical cây98,99% và HGBT100% cùng mẫu số nên không đổi.
Không cộng các hàng con vào tổng Figure1 lần nữa.

- **Đã chạy đủ trường hợp (%):** `100 × trường hợp đủ seed / grid trường hợp nguồn`.
  Một trường hợp là dataset × model × điều kiện; chỉ cần một cấu hình đã train đủ
  original repeats. Noise168/168, Rotation224/224, Smoothing240/240 đều100% ở cột này.
  Feature importance111/285 và removal200/560 chưa đủ grid gốc.
- **So với ngân sách tìm tham số (%):** `100 × cấu hình đủ seed / ngân sách cấu hình
  tham chiếu`. Ba cơ chế dùng ngân sách hạng20/20/60 của script tác giả, nên lần
  lượt khoảng5%,5%,1,67%. Đây chỉ là ước lượng khối lượng, không phải % thành công
  của quy trình HPO; chưa tìm lại HPO khi dùng cấu hình công bố. Hạng có default/gap
  nên không phải phép đếm lịch sử chính xác. Hoán vị tái dùng output, không nhân vào fit.

Dấu **≥** là mức tối thiểu có bằng chứng. Benchmark chỉ cộng các nhóm model không
trùng:171cặp cây default,56SAINT,24HGBT và72cặp MLP/ResNet/FT trong cohort cân bằng:
ít nhất323/437cặp dataset-model gốc. Không suy ra mọi model đều xong chỉ vì một setting
có output. Cột ngân sách dùng90.311cấu hình/174.800 (437cặp ×400).
Cap50K: đối chiếu các cặp trong CSV Figure16–17;70cặp nằm trong grid default local,
trừ bảo thủ6default chưa đủ seed, bảo đảm ít nhất64/87cặp có fit. Chưa chứng minh paired
10K/50K hoặc đã hoàn thành biểu đồ tự chạy gốc. HPO50K vẫn dùng tổng38.006nhóm đã audit
so ngân sách Figure1 như trước, với giới hạn cohort được ghi rõ.

Các Figure chia sẻ training không được cộng lại thành một % full-paper. Nhánh chưa
có output tự train đúng phạm vi là0%; tài liệu và phân tích CSV ghi **Không áp dụng**
ở hai cột training, kèm trạng thái hành động cụ thể. 27/40Figure IDs (67,5%) chỉ là
độ phủ phân tích CSV tác giả, hiển thị riêng.

Mỗi hàng mở được **Phạm vi gốc & phần còn thiếu**, gồm cơ sở tính từng cột, mẫu số
và giới hạn. CSV export giữ số liệu và nguồn của cả hai thước đo.
Mục **Khối lượng đã chạy · không phải % paper** hiện lại bảng catalog đầy đủ giống
PDF, gồm cả default/SAINT/50K và các tỷ lệ gần100%. Reproduce có hai chế độ ngân
sách nhưng chỉ tổng hợp output đã có trong coverage; không tăng tỷ lệ training.
100% grid là đã có đủ trường hợp/seed, không chứng minh điểm khớp paper hoặc dữ
liệu/split lịch sử tương đương.
`data/progress_targets.json` lưu grid nguồn; `prepare_progress.py` chỉ là công cụ
maintainer, không được web gọi. Không training mới hoặc thay đổi kết quả để tính %.

## Nguồn và kiểm chứng

`upstream/` giữ app và sáu file lõi của demo gốc **nguyên byte**, commit
`e9fce1eba2fb498b9571b33a331832a3eef63626`, kiểm tra bằng `source.json`.
UI được tổ chức lại; adapter chỉ giới hạn RF/BLAS ở một luồng, ghi warning và kiểm soát
khi chạy. Model/preprocessing/transforms của demo gốc không bị viết lại.
Riêng phân tích CSV benchmark dùng `src.analysis` đã được repository đối chiếu R,
thay cho sampler NumPy giản lược của demo tham khảo; giữ default-first, R RNG,
normalization trước khi ẩn model, và validation-only selection. Test kiểm tra parity.

Snapshot kết quả tự train giữ nguyên **02:00 ngày 28/11/2026**, baseline `d78cfd6`.
Ba grid là một cấu hình validation-selected công bố/điều kiện, đủ original auto seeds;
chưa replay toàn bộ HPO/shuffles và chưa full paper. Không sửa PDF trong lượt này.
Paper/Ours ba cơ chế dùng cùng cohort và mốc normalization tác giả; không clip điểm.
Bảng per-dataset Figure18/21/23/24 được chuẩn hóa để khớp Figure2/4b/5 tại `1e-12`.
Ẩn model không thay mốc. Benchmark của hai nguồn vẫn giữ cohort/ngân sách riêng.

`data/manifest.json` khóa 35 nguồn đã lưu. Hash CSV/JSON chỉ chuẩn hóa xuống dòng
CRLF thành LF; numeric NPZ đối chiếu nguyên byte. Thiếu hoặc sửa nguồn sẽ báo lỗi.
`prepare_data.py` chỉ là công cụ maintainer; app không gọi nó. Không upload dữ liệu
live, CSV người dùng, weights hoặc cache khi push repository.

Nguồn Reproduce mới có manifest riêng và bảng metric nén để kiểm lại không cần train.
`prepare_reproduce.py` đọc checkout nghiên cứu, ghép các nhóm đủ seed từ ledger đã
audit, giữ quan sát đã chứng nhận trước khi có lượt chạy trùng; không chọn theo test.
CLI maintainer (không chạy khi mở app):

```powershell
python demo/prepare_reproduce.py --research ../tabular-study --summary-candidates .cache/reproduce-refresh/summary-candidates.txt
```

Danh sách `summary-candidates.txt` là các đường dẫn local tới JSON output; chỉ file
khớp hash trong audit mới được đọc làm nguồn. Không quét credential hay gửi request mạng.

## Kiểm tra

```powershell
python -m unittest discover -s demo/tests -v
```

[Test và giới hạn](VERIFICATION.md). Mọi output của smoke hiển thị cho người dùng
đều tính từ dữ liệu thật; dữ liệu sinh trong unit test không được dùng làm kết quả demo.

```text
demo/
  app.py                 navigation và kết quả đã lưu
  live.py, live_ui.py     adapter và UI cho demo gốc
  benchmark*.py          CSV và engine phân tích đã đối chiếu R
  reproduce_data.py     đọc đường HPO mới, hai chế độ ngân sách
  reproduce_analysis.py bộ tổng hợp offline từ metric đã lưu, không import trainer
  prepare_reproduce.py  maintainer CLI ghép nguồn đã audit; app không gọi
  evidence.py, charts.py đọc bằng chứng và plot
  inventory.py          phạm vi paper và danh mục
  progress_ui.py        tiến độ ước lượng, không lấy pilot làm mẫu số
  progress_estimates.py công thức và tử số/mẫu số theo paper
  upstream/             source demo gốc đã pin
  data/                 hash, normalization và trạng thái snapshot
  tests/                parity và các luồng app
  run.ps1               khởi động localhost
```
