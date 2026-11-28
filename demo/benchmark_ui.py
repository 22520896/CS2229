"""Automatic, read-only Paper/Reproduce benchmarks with one or four panels."""

import pandas as pd
import streamlit as st

from demo import evidence as E
from demo.charts import benchmark_chart, benchmark_grid, benchmark_panel_title
from demo import reproduce_data as R

PANELS = {
    "Numeric · classification": "numerical_classification_medium",
    "Numeric · regression": "numerical_regression_medium",
    "Categorical · classification": "categorical_classification_medium",
    "Categorical · regression": "categorical_regression_medium",
}
ALL_PANELS = "Tất cả · 2×2"


def source_frames(source, mode=R.PER_MODEL):
    """Reproduce is OUR verified summary CSV, never the author's cached raw CSV."""
    return {
        name: E.benchmark_series("Paper", panel)
        if source == "Paper"
        else R.series(panel, mode)
        for name, panel in PANELS.items()
    }


def render():
    E.verify_sources()
    # Retain existing browser sessions when replacing the old source labels.
    current = st.session_state.get("bench_source")
    if current == "CSV của bạn":
        st.session_state["bench_source"] = "Reproduce"
    elif current == "Paper · đã kiểm chứng":
        st.session_state["bench_source"] = "Paper"
    a, b = st.columns([1, 2])
    source = a.radio(
        "Nguồn kết quả", ["Paper", "Reproduce"], horizontal=True, key="bench_source"
    )
    panel_name = b.selectbox("Nhóm dữ liệu", [ALL_PANELS, *PANELS], key="bench_panel")
    mode = R.PER_MODEL
    if source == "Reproduce":
        mode = st.radio(
            "Ngân sách HPO",
            [R.PER_MODEL, R.BALANCED],
            horizontal=True,
            key="bench_reproduce_budget_mode",
        )
    frames = source_frames(source, mode)
    budget = (
        st.slider("Ngân sách hiển thị", 10, 400, 400, 10, key="bench_paper_budget")
        if source == "Paper"
        else None
    )
    options = list(
        dict.fromkeys(
            model for frame in frames.values() for model in frame.model.unique()
        )
    )
    key = "bench_" + source.lower() + "_models"
    if key in st.session_state:
        st.session_state[key] = [
            model for model in st.session_state[key] if model in options
        ]
    models = st.multiselect("Model", options, default=options, key=key)
    if not models:
        st.info("Chọn ít nhất một model.")
        return
    selected = frames if panel_name == ALL_PANELS else {panel_name: frames[panel_name]}
    visible = {}
    exports = []
    for name, frame in selected.items():
        block = frame.loc[frame.model.isin(models)].copy()
        if budget is not None:
            block = block.loc[block["rank"] <= budget].copy()
        visible[name] = block
        exports.append(block.assign(panel=PANELS[name], source=source))
    if source == "Reproduce":
        st.caption(
            "Cùng tập dataset; mỗi model dừng tại ngân sách đủ seed."
            if mode == R.PER_MODEL
            else "Cùng tập dataset và cùng ngân sách cho tất cả model."
        )
    if panel_name == ALL_PANELS:
        figure = benchmark_grid(visible)
    else:
        block = visible[panel_name]
        if block.empty:
            st.info("Nhóm này không có output cho model đã chọn.")
            return
        figure = benchmark_chart(
            block, log_x=True, title=benchmark_panel_title(panel_name, block)
        )
    st.plotly_chart(figure, width="stretch", key="bench_chart")
    with st.expander("Số liệu & nguồn"):
        data = pd.concat(exports, ignore_index=True)
        st.dataframe(data, hide_index=True, width="stretch")
        st.download_button(
            "CSV đường HPO",
            data.to_csv(index=False).encode("utf-8-sig"),
            "benchmark-" + source.lower() + ".csv",
            "text/csv",
            key="bench_download",
        )
        path = (
            "figures/figure_01.csv"
            if source == "Paper"
            else "demo/data/reproduce_curves.csv"
        )
        if source == "Paper":
            st.markdown(f"[CSV nguồn]({E.link(path)})")
        else:
            st.caption("Nguồn: " + path + " · snapshot 28/11/2026")
            limits = data.groupby(["panel", "model"], as_index=False)["rank"].max()
            st.dataframe(
                limits.rename(
                    columns={"panel": "Nhóm", "model": "Model", "rank": "Lượt HPO"}
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "SAINT có ít cấu hình hơn nên chế độ cân bằng chỉ còn 2–3 lượt ở numeric. Đường ngắn không phải tổng số lượt đã train."
            )
        st.caption(
            "15 hoán vị · Default-first · Chọn cấu hình bằng validation · Đường chấm là default. Paper và Reproduce có cohort/ngân sách riêng, không ghép thành phép so trực tiếp."
        )
