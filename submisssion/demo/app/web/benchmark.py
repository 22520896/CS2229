"""CSV inputs from the original demo, with the already R-verified analysis engine."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from web import data as storage
storage.ensure_reference()
from upstream.core.benchmark import read_results
from web import analysis as A


def read_csv(source):
    if isinstance(source, bytes):
        source = BytesIO(source)
    elif isinstance(source, str):
        source = Path(source).expanduser()
        if not source.is_file() or not source.name.endswith((".csv", ".csv.gz")):
            raise ValueError("Chọn file CSV hoặc CSV.GZ tồn tại.")
    frame = read_results(source)
    if frame.empty:
        raise ValueError("CSV không có kết quả.")
    if len(frame) > 500000:
        raise ValueError(
            "CSV vượt 500.000 dòng; chọn một nhóm benchmark cho demo local."
        )
    for column in (A.VALID, A.TEST):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    if frame[[A.MODEL, A.TASK]].isna().any().any():
        raise ValueError("CSV thiếu tên model hoặc dataset.")
    if frame[[A.VALID, A.TEST]].notna().all(axis=1).sum() == 0:
        raise ValueError("CSV không có cặp validation/test hợp lệ.")
    return frame


def curves(frame, panel, shuffles, max_iter):
    if "benchmark" in frame:
        frame = frame.loc[frame.benchmark.eq(panel)].copy()
    else:
        frame = frame.copy()
    if "mean_time" in frame:
        frame = frame.loc[frame.mean_time.notna()].copy()
    frame[A.MODEL] = frame[A.MODEL].replace(A.ALIASES)
    if frame.empty:
        raise ValueError("Nhóm benchmark không có kết quả hợp lệ.")
    if not 3 <= shuffles <= 30 or not 1 <= max_iter <= 400:
        raise ValueError("Ngân sách phân tích ngoài phạm vi demo.")
    regression = "regression" in str(panel)
    if panel == "numerical_regression_medium":
        frame = frame.loc[frame[A.MODEL].ne("HistGradientBoostingTree")].copy()
    # random_search completes the model/task/rank grid; check memory before creating it.
    largest = int(frame.groupby([A.MODEL, A.TASK]).size().max()) + 1
    estimate = (
        frame[A.MODEL].nunique() * frame[A.TASK].nunique() * largest * shuffles * 120
    )
    if estimate > psutil.virtual_memory().available * 0.5:
        raise ValueError(
            "CSV cần nhiều RAM để tổng hợp. Chọn một nhóm nhỏ hơn hoặc giảm số hoán vị."
        )
    has_defaults = "hp" in frame and frame.hp.eq("default").any()
    if "hp" not in frame:
        frame["hp"] = "random"
    elif frame.hp.isna().any():
        raise ValueError(
            "Cột hp có giá trị trống; xác định default/random trước khi phân tích."
        )
    normalized = A.normalize(
        frame, quantile=0.5 if regression else 0.1, clip_test=regression
    )
    if not normalized[[A.VALID, A.TEST]].notna().all(axis=1).any():
        raise ValueError("CSV không đủ biến thiên để chuẩn hóa và tính đường HPO.")
    search = A.random_search(
        normalized, shuffles=shuffles, default_first=has_defaults, match_tasks=True
    )
    averaged = A.across_tasks(search, ("rank", A.MODEL, "shuffle"), skip_missing=True)
    result = A.bands(averaged, ("rank", A.MODEL))
    result = result.loc[result["rank"] <= max_iter].copy()
    result["datasets"] = frame[A.TASK].nunique()
    return result.rename(columns={A.MODEL: "model"}), bool(has_defaults)




from web import results as E

PER_MODEL = "Theo từng model"
BALANCED = "Cân bằng giữa các model"


def verify_benchmark_sources():
    try:
        E.storage.verify_sources(["ours/benchmark_curves.csv", "ours/benchmark_configurations.csv.gz", "reference/benchmark_verification.json"])
    except ValueError as error:
        raise ValueError("Nguồn Reproduce không khớp") from error


def metadata():
    return E.storage.json_resource("reference/benchmark_verification.json")


def series(panel, mode=PER_MODEL):
    verify_benchmark_sources()
    if mode not in (PER_MODEL, BALANCED):
        raise ValueError("Unknown benchmark budget view")
    kind = "categorical" if panel.startswith("categorical") else "numeric"
    task = "regression" if "regression" in panel else "classification"
    frame = E.csv("ours/benchmark_curves.csv")
    frame = frame.loc[frame.group.eq(kind) & frame.task.eq(task)].copy()
    if mode == BALANCED:
        scope = next(
            p for p in metadata()["panels"] if p["group"] == kind and p["task"] == task
        )
        frame = frame.loc[frame.hpo_budget.le(scope["common_budget"])].copy()
    frame = frame.rename(
        columns={
            "hpo_budget": "rank",
            "model_name": "model",
            "mean_test": "mean",
            "min_test": "low",
            "max_test": "high",
        }
    )
    frame.attrs["per_model_budget"] = mode == PER_MODEL
    return frame.sort_values(["model", "rank"]).reset_index(drop=True)



import streamlit as st

from web.charts import benchmark_chart, benchmark_grid, benchmark_panel_title


PANELS = {
    "Numeric · classification": "numerical_classification_medium",
    "Numeric · regression": "numerical_regression_medium",
    "Categorical · classification": "categorical_classification_medium",
    "Categorical · regression": "categorical_regression_medium",
}
ALL_PANELS = "Tất cả · 2×2"


def source_frames(source, mode=PER_MODEL):
    """Reproduce is OUR verified summary CSV, never the author's cached raw CSV."""
    return {
        name: E.benchmark_series("Paper", panel)
        if source == "Paper"
        else series(panel, mode)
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
    mode = PER_MODEL
    if source == "Reproduce":
        mode = st.radio(
            "Ngân sách HPO",
            [PER_MODEL, BALANCED],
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
            if mode == PER_MODEL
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
            "paper/benchmark.csv"
            if source == "Paper"
            else "ours/benchmark_curves.csv"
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
