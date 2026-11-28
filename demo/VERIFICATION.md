# Kiểm chứng demo · 28/11/2026

Windows/Python 3.12.14; dependencies trong `requirements-lock.txt`.

| Kiểm tra | Kết quả |
| --- | --- |
| `python -m unittest discover -s demo/tests -v` | 31/31 pass |
| Test hiện có `tests/` | 9/9 pass |
| Test hiện có `reproduce/tests/` | 4/4 pass |
| Ruff và Mypy · 10 module ứng dụng | Pass |
| Source demo gốc | App, README, dependencies và sáu core files nguyên byte, đúng commit/hash |
| Live smoke · Electricity thật | 13 fit thành công: boundary RF/MLP, smoothing, add, removal, rotation và pruned rotation |

Smoke dùng 1.000 train / 500 test, seed 0; tổng khoảng 5,84 giây trong lần đo.
Đây là phép thử tính năng nhỏ, không phải ước lượng thời gian full benchmark.
Test so adapter với trực tiếp core gốc: preprocessing, các score và labels khớp;
nhãn test không đổi. RF/BLAS chỉ giới hạn số luồng, không đổi estimator/formula.
Kiểm tra độc quyền một action và không train do mở trang/đổi bộ lọc.

33 nguồn kết quả giữ hash. Đường Paper main/per-dataset khớp `1e-12` cho Figure2,
4b và 5 (hai mức pruning). CSV/JSON round-trip, seed/repeats và numeric samples
được kiểm tra. Hash CSV/JSON hỗ trợ CRLF/LF; NPZ vẫn byte-exact.
CSV benchmark được kiểm schema và tính bằng engine đã đối chiếu R; normalization
không phụ thuộc bộ chọn ẩn model. Giữ separate source/cohort và không ngoại suy HPO.

AppTest kiểm tra năm module gốc, prepare/run, giữ output/state qua đổi trang,
empty/error states và nguồn thiếu/hash sai. Không lưu trạng thái button/download
như input để tránh kích hoạt lại action hoặc lỗi read-only widget.
Bảng paper scope không có giá trị 100% cho grid đại diện: các % là ước lượng ngân sách cấu hình theo source gốc, có công thức và mẫu số;
phân tích CSV tác giả nằm riêng. Unit fixtures không dùng làm output sản phẩm.

Không sửa thuật toán/kết quả V2, notebook, numeric source hay PDF. Không gửi job
Kaggle/Dell/Desktop và không bật schedule. Local live chỉ chạy các smoke nhỏ và
các action do người dùng bấm. Chưa kiểm tra bằng screen reader hoặc thiết bị mobile.
Streamlit không có bước production build riêng; kiểm bằng khởi động, HTTP health,
AppTest, lint và type-check. Server local được giữ chạy theo yêu cầu host của người dùng.

Đã xem trực tiếp trong Codex: RF/MLP fit Electricity, hai heatmap và train/test score; bảng tiến độ theo paper, chi tiết phạm vi và trạng thái chưa định lượng.

Cập nhật multi-case: 31 demo tests (44 tổng với hai bộ cũ). Rotation chọn đồng thời
pruning0/50, Smoothing chọn covariance thường/robust, Removal chọn nhánh giữ/bỏ.
Adapter từng nhánh khớp lời gọi core gốc; plot gộp giữ variant và không gộp nhầm mean.
Unit test kiểm tra một action, state, lựa chọn rỗng, số series và phép tính tiến độ.
Smoke mới trên 3 dataset thật: 12 RF rotation fits + 4 RF covariance fits hoàn tất;
4,46 giây trong lần đo này, không phải benchmark hiệu năng. Điểm smoke không cộng
vào tiến độ. CSV cache không commit; source URL/hash/rows lưu ở dataset_sources.json.
Progress targets được xuất từ projection ablation đã kiểm SHA-256, budget lấy từ
src.analysis; numerator chỉ đếm cấu hình đủ seed. Benchmark giữ 59 setting nhãn
gốc, 437 cặp model-dataset × 400. Kiểm test Noise/Rotation5%, Smoothing100/60%,
50K numerator38.006; không gán 100% từ một grid cấu hình chọn sẵn.

Đã kiểm trực tiếp trong Codex: ba dataset xanh ở đầu dropdown, Rotation chạy cả giữ toàn bộ/bỏ50% trên cùng plot với 4 series RF/GBT, bảng % ước lượng và cách tính.

Cập nhật local hai cột tiến độ:22test liên quan (AppTest/evidence/scope) pass, không
train trong lượt này. Kiểm tra missing-condition làm giảm độ phủ trường hợp và ngân
sách theo hai mẫu số riêng. Ba grid100% ở cột trường hợp, nhưng5%/5%/1,67% ở cột ngân
sách. Các nhánh removal dùng grid nguồn, không dùng pilot làm mẫu số. Benchmark323/437
và50K64/87được đánh dấu cận dưới, không tuyên bố đã hoàn tất các phân tích hình.
Manifest thêm hai CSV nguồn50K đã có,35inputs; source kết quả/model/PDF giữ nguyên.
Thay đổi chỉ ở working tree local; chưa stage/commit/push.

Cập nhật local Benchmark:20test liên quan pass. Tất cả hiển thị bốn panel 2×2,
nguồn Reproduce tự đọc evidence/v2_benchmark.csv, không còn upload/path/read/compute
trong giao diện. Kiểm các điểm X/Y và dải từng panel khớp biểu đồ riêng, legend không
lặp và bật/tắt theo model. Ngân sách2/3/29/22giữ nguyên; không ngoại suy hay refit.
Đổi Paper/Reproduce, nhóm/all, model và chuyển trang đều được AppTest kiểm tra.
Nguồn gốc/PDF/results không đổi, chỉ local working tree; chưa commit/push.

Cập nhật riêng Benchmark Reproduce từ snapshot28/11:41demo tests +9analysis tests
+4reproduce tests đều pass (54tổng). Ruff pass; Mypy6module pass. Python reducer
khớp bốn bảng R cũ trong sai số lớn nhất1,344e-14 (ngưỡng1e-12). Auditor độc lập
kiểm lại mọi điểm mean/min/max từ metric CSV nén, chọn bằng validation, giữ lần
đầu khi hòa;15hoán vị từ R MT19937seed0. Không train lại benchmark.

Pool đã ghép90.645nhóm đầy đủ, thêm2.373nhóm so với25/11; tổng HPO từng phạm vi
khớp coverage đã lưu. Cùng cohort4/3/5/12dataset, chế độ mặc định dừng riêng từng
model: cây numeric382–400lượt; MLP/ResNet/FT82–102lượt; SAINT2–3lượt. Chế độ cân
bằng là prefix chính xác2/3/29/23lượt. Không giữ nguyên giá trị cuối để kéo dài đường.
Lượt failed/timeout, seed thiếu và lượt chạy trùng không thành cấu hình bổ sung.
Manifest mới độc lập; test sửa nguồn Reproduce xác nhận Paper vẫn đọc được.

AppTest kiểm all2×2/từng nhóm, bộ lọc model, hai chế độ, bảng/CSV và giữ state khi
đổi trang; không upload, refit hoặc phân tích lại lúc render. Đối chiếu baseline
xác nhận249file ngoài phạm vi không đổi, gồm nguồn Paper, kết quả, tiến độ, notebook
và PDF;35hash nguồn cũ vẫn pass. Không dùng Computer Use theo yêu cầu người dùng.
Chỉ local, chưa stage/commit/push.

Theo yêu cầu28/11, bỏ Decision boundary khỏi navigation, control và renderer;
phiên cũ đang chọn mục này tự chuyển về Benchmark. Bốn chức năng còn lại giữ nguyên.
11AppTest/navigation/benchmark tests pass; Ruff và Mypy2module pass. Source demo
gốc đã pin và toàn bộ manifest kết quả vẫn khớp; không sửa core hoặc dữ liệu.
Chỉ local, không Computer Use và chưa push.

Cập nhật nhánh removal: cả feature giữ lại/bị loại chạy đúng các model đã chọn.
Adapter mở rộng dùng nguyên RF ranking, phép tách feature và hàm fit của core gốc;
giữ entry point legacy để đối chiếu GBT cũ. Tỷ lệ0 không có điểm bị loại, không
tạo số giả. Cache removal cũ được vô hiệu theo phiên bản chính sách, yêu cầu bấm
Chạy demo lại; các module khác giữ cache/state.

Tag model trên live/saved-results/Benchmark: Tree-based xám đậm#334155, DNN nâu
đậm#795548; hai màu riêng, không dùng màu đường model. Chỉ sửa tên hiển thị/meta;
ID model, legend group Benchmark, X/Y, dải điểm, CSV và bộ kết quả giữ nguyên.
46demo tests +9analysis +4reproduce =59tests pass; Ruff/format và Mypy5module pass.
Test RF/MLP nhánh bị loại khớp lời gọi fit trực tiếp trên đúng feature/seed, nhãn
train/test không đổi. AppTest kiểm bốn đường hai model/hai nhánh và empty0%.
Smoke Electricity1000train/500test:9fit GBT/RF/MLP hoàn tất, không warning, khoảng
7,96giây (không phải benchmark hiệu năng); kết quả không cộng vào tiến độ paper.
Core pin và mọi manifest kết quả pass; file ngoài phạm vi khớp baseline trước sửa.
Không dùng Computer Use, không gửi job, chưa stage/commit/push.

Cập nhật tab tiến độ giữ bảng và hai cột%: năm hàng con Figure1 tách cây/DNN,
HGBT riêng. Cột ngân sách dùng phạm vi nguồn, cột Đã thực hiện hiện số và%catalog
như PDF. Numeric cây39.058/39.600=98,63%catalog nhưng39.058/42.000≈93,00%paper;
không thay mẫu số35setting nguồn thành33setting đã chốt. Categorical cây98,99%,
HGBT100% giữ đúng số nguồn. Độ phủ cặp DNN chỉ ghi cận dưới đã chứng minh từ
cohort, không suy mọi cặp hoàn tất từ tổng HPO. Các hàng con không tính hai lần.

Khối lượng đã chạy vẫn trong expander cũ, hiện đủ numerator/denominator/%catalog;
SAINT/default50K gần100% giữ rõ phạm vi. Mô tả Benchmark có cả từng model/cân bằng;
không coi tổng hợp Reproduce là training mới. Cảnh báo100%grid không phải parity
nằm trong phần giải thích cũ, không thêm cột hay đổi layout.
14test liên quan pass (scope, AppTest, navigation, export, thay mẫu số nguồn);
Ruff/format và Mypy3module pass. Golden toàn bộ ước lượng Figure cũ không đổi;
260file ngoài phạm vi khớp baseline, mọi manifest nguồn cũ/mới pass. Không sửa
output/PDF/thuật toán, không training/job/Computer Use, chưa stage/commit/push.
Không restart server CMD do người dùng tự host.

Nhãn Benchmark đổi theo bố cục Figure1: tiêu đề nhóm feature theo hàng và
Classification/Regression kèm số dataset của cohort thực tế. Reproduce giữ4/3/5/12;
bỏ chú thích trần iteration ở cả chế độ2×2 và một ô. Sáu test Benchmark/model-group
pass; Ruff/check-format pass. Toàn bộ120trace của hình Reproduce khớp nguyên bản
trước sửa; các manifest và CSV kết quả không đổi. PNG của slide được xuất lại từ
cùng CSV, kiểm tra hiển thị; không Computer Use, training, restart server hoặc push.

## Bản đưa lên kho nộp · 28/11/2026

50/50 test demo, 9/9 test phân tích và 4/4 test reproduce pass; check_results xác
nhận 899 nhóm, 632 ô grid và 1.556 fit gốc, kiểm numeric ba mẫu tại1e-12. Ruff
check/format pass; Mypy chạy bằng Python3.12, 12 module ứng dụng pass. Không có
bước production build riêng cho Streamlit. AppTest kiểm thao tác, state và export.

Nguồn cũ và pool Reproduce mới giữ nguyên manifest; các reducer được kiểm bằng
output đã lưu, không benchmark train mới. Hình trình bày được đóng gói riêng tại
reproduce/figures/presentation, giữ provenance và không sửa PDF báo cáo cũ. Không
deploy, bật schedule, khởi động lại web hoặc tiếp tục các queue training đã dừng.
