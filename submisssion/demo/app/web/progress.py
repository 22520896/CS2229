"""Paper inventory: analysis coverage and self-training scope remain separate."""

import pandas as pd

from web.results import csv, link

FIGURES = {
    1: "Benchmark HPO",
    2: "Target smoothing",
    3: "Đặc trưng giữ lại / bị loại",
    4: "Loại và thêm feature",
    5: "Rotation",
    6: "Ngân sách thời gian · numeric",
    7: "Ngân sách thời gian · categorical",
    8: "10K/50K · numeric classification",
    9: "10K/50K · numeric regression",
    10: "10K/50K · categorical classification",
    11: "10K/50K · categorical regression",
    12: "Numeric classification · từng dataset",
    13: "Numeric regression · từng dataset",
    14: "Categorical classification · từng dataset",
    15: "Categorical regression · từng dataset",
    16: "50K · numeric",
    17: "50K · categorical",
    18: "Smoothing · từng dataset",
    19: "Decision boundary",
    20: "Đặc trưng giữ lại / bị loại · từng dataset",
    21: "Noise · từng dataset",
    22: "Feature removal · từng dataset",
    23: "Rotation · từng dataset",
    24: "Rotation sau loại 50% feature",
    25: "Lọc numeric regression",
    26: "Lọc numeric classification",
    27: "Lọc categorical regression",
    28: "Lọc categorical classification",
    29: "Lọc 50K · numeric regression",
    30: "Lọc 50K · numeric classification",
    31: "Lọc 50K · categorical regression",
    32: "Lọc 50K · categorical classification",
    33: "Bayesian search · classification",
    34: "Bayesian search · regression",
    35: "40K estimators / patience · numeric",
    36: "40K estimators / patience · categorical",
    37: "Thời gian 40K estimators · numeric",
    38: "Thời gian 40K estimators · categorical",
    39: "Tune số cây · numeric",
    40: "Tune số cây · categorical",
}
GROUPS = [
    "numeric_classification",
    "numeric_regression",
    "categorical_classification",
    "categorical_regression",
]
COVERAGE_LABELS = {
    "settings_numeric": "Numeric · thiết lập có output",
    "settings_categorical": "Categorical · thiết lập có output",
    "default_numeric_trees": "Numeric · default RF/GBT/XGB",
    "default_categorical_trees": "Categorical · default RF/GBT/XGB",
    "numeric_hpo": "Numeric · HPO RF/GBT/XGB",
    "categorical_hpo": "Categorical · HPO RF/GBT/XGB",
    "hgbt": "Categorical · HPO HGBT",
    "numeric_neural_hpo": "Numeric · HPO 4 neural",
    "categorical_neural_hpo": "Categorical · HPO 4 neural",
    "saint": "SAINT · defaults",
    "50k": "Train cap 50K · defaults",
    "noise_features": "Noise · cấu hình công bố",
    "rotation": "Rotation · cấu hình công bố",
    "target_smoothing": "Smoothing · cấu hình công bố",
}


def coverage():
    frame = csv("ours/experiment_coverage.csv")
    expected = 100 * frame.complete / frame.reference
    if (expected - frame.percent).abs().max() > 1e-10:
        raise ValueError("Tỷ lệ độ phủ không khớp mẫu số")
    frame["Hạng mục"] = frame.key.map(COVERAGE_LABELS)
    frame["Đã đủ / tham chiếu"] = (
        frame.complete.map(lambda n: f"{n:,}")
        + " / "
        + frame.reference.map(lambda n: f"{n:,}")
    )
    frame["Đơn vị"] = frame.unit.map(
        {
            "setting": "Thiết lập",
            "full-repeat configuration": "Cấu hình đủ seed",
            "published-parameter condition cell": "Ô điều kiện công bố",
        }
    )
    frame["Độ phủ (%)"] = frame.percent
    frame["Phạm vi"] = "Catalog/ngân sách đã chốt · không phải toàn paper"
    frame.loc[
        frame.key.isin(["noise_features", "rotation", "target_smoothing"]), "Phạm vi"
    ] = "Một cấu hình/điều kiện; đủ repeats"
    return frame[["Hạng mục", "Đã đủ / tham chiếu", "Độ phủ (%)", "Đơn vị", "Phạm vi"]]


def paper_inventory():
    from web.coverage import all_estimates, figure_estimate, progress_fields

    estimates = all_estimates()
    rows = []
    source = csv("ours/figure_inventory.csv")
    for r in source.itertuples():
        n = r.figure
        own = "Chưa có thực nghiệm đúng phạm vi"
        if n in [1, 6, 7, *range(8, 18)]:
            own = "Benchmark/HPO một phần"
        if n in [2, 18]:
            own = "Đủ lưới công bố · 15 dataset"
        if n in [3, 20, 22]:
            own = "Đại diện · 8 dataset"
        if n == 4:
            own = "4b đủ lưới; 4a chạy đại diện"
        if n == 21:
            own = "Đủ lưới công bố · 14 dataset"
        if n in [5, 23, 24]:
            own = "Đủ lưới công bố · 14 dataset"
        rows.append(
            {
                "ID": f"Figure {n}",
                "Nội dung": FIGURES[n],
                "Loại": "Hình chính" if n <= 5 else "Hình phụ lục",
                "Phân tích tác giả": "Đã chạy lại phân tích từ CSV"
                if r.author_results_analysis
                else "Chưa có đầu vào",
                **progress_fields(figure_estimate(n, estimates)),
                "Tự chạy": own,
                "Bằng chứng": link("notebooks/" + r.author_notebook)
                if r.author_results_analysis
                else "",
            }
        )
    hpo = csv("reference/hyperparameter_catalog.csv")
    for table, group in hpo.groupby("table"):
        rows.append(
            {
                "ID": f"Table {table}",
                "Nội dung": str(group.model.iloc[0]) + f" · {len(group)} tham số",
                "Loại": "Bảng siêu tham số",
                "Phân tích tác giả": "Đã trích bảng tham số",
                "Tự chạy": "Dùng cấu hình công bố; HPO có phạm vi riêng",
                "Bằng chứng": link("notebooks/appendix_a1_a3_catalog.ipynb"),
            }
        )
    rows.append(
        {
            "ID": "A.1",
            "Nội dung": "Danh mục benchmark · 57 thiết lập",
            "Loại": "Danh mục",
            "Phân tích tác giả": "Đã kiểm tra 57 thiết lập với OpenML",
            "Tự chạy": "57/57 có output; không phải đủ HPO",
            "Bằng chứng": link("notebooks/appendix_a1_a3_catalog.ipynb"),
        }
    )
    coeff = csv("reference/regression_coefficients.csv")
    for name, group in coeff.groupby("analysis"):
        rows.append(
            {
                "ID": "A.4 · " + name,
                "Nội dung": f"Hồi quy · {len(group)} hệ số",
                "Loại": "Phân tích định lượng",
                "Phân tích tác giả": "Đã chạy lại hồi quy; kiểm tra kết quả Python–R",
                "Tự chạy": "Phân tích từ CSV tác giả",
                "Bằng chứng": link("notebooks/appendix_a4_regression.ipynb"),
            }
        )
    for identifier, title, status in [
        ("A.2", "Chi tiết benchmark và thời gian", "Có phân tích Figure6–17"),
        ("A.3", "Không gian siêu tham số", "Đã trích 8 bảng / 70 mục tham số"),
        ("A.5", "Quy trình chọn dataset", "Thiếu log ứng viên để tái lập đầy đủ"),
        ("A.6", "Đối chiếu benchmark khác", "Chưa tái lập toàn bộ phép đối chiếu"),
        ("A.7", "Bayesian optimization", "Đã phân tích Figure 33–34"),
        ("A.8", "Thảo luận Kadra et al.", "Thảo luận; không có % training riêng"),
        (
            "A.9",
            "Độ quan trọng siêu tham số",
            "Có Figure 39–40; thiếu nhánh 40K estimators",
        ),
        ("A.10", "Hướng dẫn dùng benchmark", "Đã ghi nguồn và hướng dẫn local"),
    ]:
        rows.append(
            {
                "ID": identifier,
                "Nội dung": title,
                "Loại": "Mục phụ lục",
                "Phân tích tác giả": status,
                "Tự chạy": "Xem phạm vi từng Figure",
                "Bằng chứng": link("evidence/appendix_sources.md"),
            }
        )
    return pd.DataFrame(rows)


def paper_scope():
    """Source HPO-budget estimates, explicitly distinct from protocol parity."""
    from web.coverage import (
        all_estimates,
        benchmark_breakdown,
        progress_fields,
    )

    estimates = all_estimates()
    rows = []
    descriptions = [
        (
            "Figure 1",
            "Benchmark",
            "4 nhóm; HPO tối đa 400 cấu hình/model/setting, default-first, chọn validation",
            "Reproduce: từng model / cân bằng · cohort 24/57 thiết lập · không train thêm",
            "Chưa đủ toàn bộ mô hình, ngân sách và quy trình gốc",
        ),
        (
            "Figure 2",
            "Target smoothing",
            "Làm trơn nhãn train; HPO hạng 60, 15 hoán vị theo script",
            "target_smoothing",
            "Một cấu hình công bố/điều kiện; chưa replay HPO và hoán vị",
        ),
        (
            "Figure 3",
            "Feature importance",
            "GBT trên feature giữ lại/bị loại; HPO hạng 20, 30 hoán vị",
            "feature_removal",
            "Case đại diện; chưa đủ grid và HPO gốc",
        ),
        (
            "Figure 4a",
            "Feature removal",
            "Loại biến ít thông tin; HPO hạng 30, 30 hoán vị",
            "feature_removal",
            "Case đại diện; chưa đủ grid và HPO gốc",
        ),
        (
            "Figure 4b",
            "Noise features",
            "Thêm biến nhiễu; HPO hạng 20, 15 hoán vị theo script",
            "noise_features",
            "Một cấu hình công bố/điều kiện; chưa replay HPO và hoán vị",
        ),
        (
            "Figure 5",
            "Rotation",
            "Có/không xoay; loại 0%/50% biến; HPO hạng 20, 30 hoán vị",
            "rotation",
            "Một cấu hình công bố/điều kiện; chưa replay HPO và hoán vị",
        ),
        (
            "Figure 6–7",
            "Ngân sách thời gian",
            "Tổng hợp theo thời gian tìm kiếm ở cả numeric/categorical",
            "Có timing tự chạy; chưa đủ phép tổng hợp gốc",
            "Phạm vi HPO/time bins còn thiếu",
        ),
        (
            "Figure 8–11, 16–17",
            "Train 10K / 50K",
            "So cùng cohort theo từng nhóm và quy mô dữ liệu",
            "Có default và HPO 50K một phần",
            "Chưa đủ paired HPO theo paper",
        ),
        (
            "Figure 12–15",
            "Điểm từng dataset",
            "Đủ model/setting và quy trình HPO trong bốn nhóm",
            "Có kết quả tự chạy một phần",
            "Không đồng nhất 57 setting A.1 với 59 nhãn Figure 1",
        ),
        (
            "Figure 18, 20–24",
            "Cơ chế · từng dataset",
            "Phân rã các thực nghiệm Figure 2–5, giữ cùng quy trình",
            "Đã có ba lưới cấu hình công bố và case removal",
            "Cùng giới hạn HPO của các hình chính; không đếm hai lần",
        ),
        (
            "Figure 19",
            "Decision boundary",
            "Electricity, feature/split/model gốc của thí nghiệm",
            "Chưa tái hiện đúng phạm vi",
            "Demo 2D local được giữ riêng, không tính là Figure 19",
        ),
        (
            "Figure 25–32",
            "Lọc dataset",
            "Các cohort lọc của paper, ở 10K và 50K",
            "Chưa có thực nghiệm đúng phạm vi",
            "Thiếu grid đối chứng và quy trình lọc gốc",
        ),
        (
            "Figure 33–34",
            "Bayesian search",
            "Random search so với Bayesian optimization",
            "Chưa tự train Bayesian benchmark",
            "Hiện mới phân tích CSV công bố",
        ),
        (
            "Figure 35–38",
            "40K estimators / patience",
            "Train với giới hạn số cây/patience dài và đo ngân sách",
            "Chưa có thực nghiệm đúng phạm vi",
            "Không phải 40K dòng train",
        ),
        (
            "Figure 39–40",
            "Tune số cây",
            "Nhánh cố định so với HPO có tune n_estimators",
            "Chưa tự train đủ hai nhánh",
            "Hiện mới phân tích CSV công bố",
        ),
        (
            "A.1–A.3",
            "Dataset / siêu tham số",
            "Danh mục 57 thiết lập và 8 bảng HPO; protocol chi tiết",
            "Đã kiểm tra 57 thiết lập với OpenML; trích 8 bảng / 70 mục tham số",
            "Kiểm tra danh mục và trích tham số; không phải train/đánh giá model",
        ),
        (
            "A.4",
            "Hồi quy định lượng",
            "Bốn mô hình hồi quy trên kết quả thực nghiệm gốc",
            "Đã chạy lại 4 phân tích hồi quy từ CSV tác giả; kiểm tra kết quả Python–R",
            "Phân tích kết quả tác giả, không phải tự train benchmark",
        ),
        (
            "A.5–A.10",
            "Các mục phụ lục khác",
            "Lọc dữ liệu, đối chiếu benchmark, Bayes và phân tích bổ sung",
            "Xem danh mục từng Figure / mục phụ lục",
            "Không gộp thành một % hoàn thành paper",
        ),
    ]
    from web.results import cells

    evidence = cells()
    for figure, name, required, own, missing in descriptions:
        mechanism = (
            own
            if own
            in {"target_smoothing", "feature_removal", "noise_features", "rotation"}
            else None
        )
        if mechanism:
            selected = evidence.loc[
                evidence.mechanism.eq(mechanism) & evidence.full_repeats
            ]
            if mechanism != "feature_removal":
                selected = selected.loc[selected.reference_grid]
            own = f"{len(selected)} ô đủ seed · {selected.dataset.nunique()} dataset · cấu hình công bố/đại diện"
        estimated = estimates[figure]
        if mechanism:
            own = f"{estimated['numerator']:,} cấu hình đủ seed khớp phạm vi gốc · một cấu hình/điều kiện"
        rows.append(
            {
                "Paper": figure,
                "Hạng mục": name,
                "Phạm vi gốc": required,
                "Đã thực hiện": own,
                **progress_fields(estimated, training=not figure.startswith("A.")),
                "Còn thiếu / giới hạn": missing,
            }
        )
        if figure == "Figure 1":
            for detail in benchmark_breakdown():
                item = detail["estimate"]
                rows.append(
                    {
                        "Paper": "Figure 1 · " + detail["label"],
                        "Hạng mục": detail["label"],
                        "Phạm vi gốc": detail["paper_scope"],
                        "Đã thực hiện": detail["completed"],
                        **progress_fields(item),
                        "Còn thiếu / giới hạn": item["missing"],
                    }
                )
    return pd.DataFrame(rows)


def work_volume():
    frame = csv("ours/experiment_coverage.csv")
    return pd.DataFrame(
        {
            "Hạng mục": frame.key.map(COVERAGE_LABELS),
            "Đã ghi nhận": frame.complete,
            "Đơn vị": frame.unit,
            "Phạm vi": frame.key.map(
                lambda key: "Lưới một cấu hình công bố/điều kiện"
                if key in {"noise_features", "rotation", "target_smoothing"}
                else "Catalog / ngân sách tự chạy đã khóa"
            ),
        }
    )



import streamlit as st

from web import results as E
from web.coverage import CASE_COLUMN, BUDGET_COLUMN


def render():
    st.header("Tiến độ theo paper")
    st.caption(
        "Hai thước đo riêng: trường hợp đủ seed và ngân sách cấu hình · Không phải % hoàn thành toàn paper"
    )
    mode = st.radio(
        "Danh mục",
        ["Thực nghiệm theo paper", "Hình & phụ lục"],
        horizontal=True,
        label_visibility="collapsed",
        key="progress_mode",
    )
    if mode == "Thực nghiệm theo paper":
        table = paper_scope()
        displayed = table[
            ["Paper", "Hạng mục", CASE_COLUMN, BUDGET_COLUMN, "Đã thực hiện"]
        ]
    else:
        table = paper_inventory()
        a, b = st.columns([2, 1])
        text = a.text_input(
            "Tìm Figure / Table",
            placeholder="Ví dụ: Figure 19, rotation, SAINT",
            key="inventory_search",
        )
        status = b.selectbox(
            "Phân tích CSV tác giả",
            ["Tất cả", "Đã có", "Chưa có"],
            key="inventory_status",
        )
        if text:
            table = table.loc[
                table.astype(str)
                .apply(
                    lambda column: column.str.contains(text, case=False, regex=False)
                )
                .any(axis=1)
            ]
        missing = table["Phân tích tác giả"].str.startswith(("Chưa", "Thiếu"))
        if status == "Chưa có":
            table = table.loc[missing]
        elif status == "Đã có":
            table = table.loc[~missing]
        displayed = table[
            [
                "ID",
                "Nội dung",
                CASE_COLUMN,
                BUDGET_COLUMN,
                "Phân tích tác giả",
                "Tự chạy",
                "Bằng chứng",
            ]
        ]
    displayed = displayed.copy()
    lower_bound = table["Mức tối thiểu"].eq(True)
    displayed[CASE_COLUMN] = [
        "Không áp dụng"
        if pd.isna(value)
        else ("≥ " if bounded else "") + f"{value:.2f}%"
        for value, bounded in zip(table[CASE_COLUMN], lower_bound)
    ]
    displayed[BUDGET_COLUMN] = displayed[BUDGET_COLUMN].map(
        lambda value: "Không áp dụng" if pd.isna(value) else f"≈ {value:.2f}%"
    )
    st.dataframe(
        displayed,
        hide_index=True,
        width="stretch",
        height="auto",
        column_config={
            "Bằng chứng": st.column_config.LinkColumn(display_text="Mở"),
            CASE_COLUMN: st.column_config.TextColumn(
                width="medium",
                help="Mỗi dataset–model–điều kiện được tính một lần khi có cấu hình đủ seed; ≥ là mức tối thiểu có bằng chứng.",
            ),
            BUDGET_COLUMN: st.column_config.TextColumn(
                width="medium",
                help="Ước lượng số cấu hình đã train so với ngân sách tìm tham số; không chứng minh đã replay HPO.",
            ),
            "Paper": st.column_config.TextColumn(width="small"),
            "Hạng mục": st.column_config.TextColumn(width="medium"),
            "Đã thực hiện": st.column_config.TextColumn(width="medium"),
        },
    )
    if mode == "Thực nghiệm theo paper":
        with st.expander("Phạm vi gốc & phần còn thiếu"):
            selected = st.selectbox(
                "Hạng mục paper", table.Paper.tolist(), key="scope_detail"
            )
            row = table.set_index("Paper").loc[selected]
            st.write("**Paper:** " + row["Phạm vi gốc"])
            st.write("**Đã làm:** " + row["Đã thực hiện"])
            st.write("**Đã chạy đủ trường hợp:** " + row["Cơ sở trường hợp"])
            st.write("**So với ngân sách tìm tham số:** " + row["Cơ sở ước lượng"])
            st.write("**Còn thiếu:** " + row["Còn thiếu / giới hạn"])
    st.download_button(
        "CSV phạm vi paper",
        table.to_csv(index=False).encode("utf-8-sig"),
        "paper-scope.csv",
        "text/csv",
        key="progress_export",
    )
    with st.expander("Cách tính hai cột %"):
        st.write(
            "Đã chạy đủ trường hợp = 100 × trường hợp có ít nhất một cấu hình đủ seed / grid trường hợp nguồn. Một trường hợp là dataset × model × điều kiện, không nhân số cấu hình HPO."
        )
        st.write(
            "Dấu ≥ là mức tối thiểu suy ra được từ các nhóm đã kiểm chứng. Không coi mọi model đều đủ trên một dataset chỉ vì dataset đó có output. Benchmark dùng 437 cặp của Figure1; nhánh 50K dùng các cặp trong CSV Figure16–17."
        )
        st.write(
            "So với ngân sách tìm tham số = 100 × cấu hình đủ seed / ngân sách cấu hình tham chiếu. Đây là ước lượng khối lượng, không phải phần trăm đã hoàn thành quy trình HPO."
        )
        st.write(
            "Noise/Rotation/Smoothing đã đủ grid nên cột đầu là 100%. Cột sau lần lượt khoảng 5%, 5%, 1,67% vì đang dùng một cấu hình công bố/điều kiện, thay vì tìm lại ở hạng 20/20/60. Hoán vị tái sử dụng output, không nhân thành lượt train."
        )
        st.write(
            "Đây là ước lượng khối lượng, không phải xác nhận đã tái hiện đúng mọi bước. Hạng HPO có default và khoảng trống nên không phải đếm chính xác lịch sử. Nhánh 50K dùng tổng nhóm HPO đủ repeats của snapshot, chưa khẳng định khớp từng cohort. Các Figure dùng chung training không được cộng lại thành % tổng."
        )
        st.write(
            "Các hàng con Figure1 tách Tree-based/DNN, vẫn chia cho số cặp gốc trong Figure1 × 400. Tỷ lệ Catalog trong cột Đã thực hiện dùng phạm vi tự chạy đã chốt, như PDF; numeric có 33 thiết lập so với 35 của Figure1 nên hai tỷ lệ khác nhau. Cột trường hợp chỉ cần một cấu hình đủ seed mỗi cặp; không phải mọi cấu hình đã đủ."
        )
        st.write(
            "100% trường hợp không xác nhận điểm đã khớp paper. Ba cơ chế dùng cấu hình chọn từ validation cao nhất của từng điều kiện trong CSV tác giả; dữ liệu/split lịch sử chưa được chứng minh tương đương. Reproduce mới chỉ tổng hợp output đã được tính trong coverage, không tự tăng các tỷ lệ."
        )
        st.markdown(
            f"[Mẫu số và nguồn]({E.link('config/progress_targets.json')}) · [Công thức]({E.link('demo/progress_estimates.py')})"
        )
    with st.expander("Khối lượng đã chạy · không phải % paper"):
        st.dataframe(coverage(), hide_index=True, width="stretch")
        st.caption(
            "Cùng bảng độ phủ như PDF: đã đủ / tham chiếu và % trong catalog đã chốt. Đây không phải % toàn paper hay mức khớp kết quả. Các ô đủ seed của ba cơ chế dùng một cấu hình công bố/điều kiện."
        )
    with st.expander("Phân tích lại kết quả tác giả"):
        st.write(
            "27/40 Figure IDs (67,5%) đã được phân tích lại từ CSV công bố. Đây là độ phủ phân tích hình, không phải % tự train hay % hoàn thành paper."
        )
        st.markdown(
            f"[Notebook và nguồn]({E.link('README.md')}) · [Phạm vi phụ lục]({E.link('evidence/appendix_sources.md')})"
        )
