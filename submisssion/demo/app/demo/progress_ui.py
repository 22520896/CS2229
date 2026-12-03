"""Paper-level scope; representative results are never a 100% denominator."""

import streamlit as st
import pandas as pd

from demo import evidence as E, inventory as I
from demo.progress_estimates import CASE_COLUMN, BUDGET_COLUMN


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
        table = I.paper_scope()
        displayed = table[
            ["Paper", "Hạng mục", CASE_COLUMN, BUDGET_COLUMN, "Đã thực hiện"]
        ]
    else:
        table = I.paper_inventory()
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
            f"[Mẫu số và nguồn]({E.link('demo/data/progress_targets.json')}) · [Công thức]({E.link('demo/progress_estimates.py')})"
        )
    with st.expander("Khối lượng đã chạy · không phải % paper"):
        st.dataframe(I.coverage(), hide_index=True, width="stretch")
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
