"""Small, consistent family tags; raw model identifiers and scores stay unchanged."""

from html import escape

TREE = "Tree-based"
DNN = "DNN"
FAMILIES = {
    "RandomForest": TREE,
    "GradientBoostingTree": TREE,
    "XGBoost": TREE,
    "HistGradientBoostingTree": TREE,
    "MLP": DNN,
    "Resnet": DNN,
    "FT Transformer": DNN,
    "SAINT": DNN,
}
TAG_COLORS = {TREE: "#334155", DNN: "#795548"}


def line_name(model, detail=""):
    title = escape(model)
    family = FAMILIES.get(model)
    if family:
        title += (
            f' <span style="font-size:10px;color:{TAG_COLORS[family]}">'
            f"[{family}]</span>"
        )
    return title + (" · " + escape(detail) if detail else "")


def line_metadata(model):
    return {"model": model, "family": FAMILIES.get(model)}



import plotly.graph_objects as go

from web.results import COLORS



def theme(fig, y_title):
    fig.update_layout(
        template="plotly_white",
        height=440,
        margin=dict(t=24, b=70, l=45, r=15),
        yaxis_title=y_title,
        legend=dict(orientation="h", y=-0.22),
        hovermode="x unified",
        font=dict(family="Arial, sans-serif", size=14),
    )
    return fig


def mechanism_chart(frame, mechanism, normalized):
    fig = go.Figure()
    for (model, source), block in frame.groupby(["model", "source"], sort=False):
        block = block.sort_values("x")
        fig.add_trace(
            go.Scatter(
                x=block.x,
                y=block.score,
                mode="lines+markers",
                name=line_name(model, source),
                meta=line_metadata(model),
                line=dict(
                    color=COLORS.get(model, "#777777"),
                    dash="solid" if source == "Paper" else "dash",
                    width=2.5,
                ),
                marker=dict(
                    size=7, symbol="circle" if source == "Paper" else "diamond"
                ),
                hovertemplate="%{y:.4f}<extra>%{fullData.name}</extra>",
            )
        )
    title = {
        "rotation": "Phép xoay",
        "noise_features": "Feature nhiễu thêm (%)",
        "target_smoothing": "Hệ số covariance",
        "feature_removal": "Feature bị loại (%)",
    }[mechanism]
    fig.update_xaxes(title=title)
    if mechanism == "rotation":
        fig.update_xaxes(tickvals=[0, 1], ticktext=["Không xoay", "Có xoay"])
    else:
        fig.update_xaxes(tickvals=sorted(frame.x.unique()))
    theme(fig, "Normalized test accuracy" if normalized else "Test accuracy")
    if not normalized:
        fig.update_yaxes(tickformat=".0%")
    return fig


def benchmark_panel_title(name, frame, include_group=True):
    """Use the paper's feature/task labels with the displayed cohort's size."""
    group, task = name.split(" · ")
    heading = {
        "Numeric": "Only numerical features",
        "Categorical": "Both numerical and categorical features",
    }[group]
    detail = (
        f"<b>{task.capitalize()}</b> ({int(frame.datasets.iloc[0])} datasets)"
        if not frame.empty
        else f"<b>{task.capitalize()}</b><br><sup>Không có model đã chọn</sup>"
    )
    return f"<b>{heading}</b><br>{detail}" if include_group else detail


def benchmark_chart(frame, show_range=True, log_x=False, title=None):
    fig = go.Figure()
    for model, block in frame.groupby("model", sort=False):
        block = block.sort_values("rank")
        color = COLORS.get(model, "#777777")
        defaults = block.loc[block["rank"].eq(0)]
        if log_x:
            block = block.loc[block["rank"].gt(0)]
        if block.empty:
            continue
        if log_x and not defaults.empty:
            fig.add_trace(
                go.Scatter(
                    x=[block["rank"].min(), block["rank"].max()],
                    y=[defaults["mean"].iloc[0]] * 2,
                    mode="lines",
                    name=line_name(model, "default"),
                    meta=line_metadata(model),
                    legendgroup=model,
                    showlegend=False,
                    line=dict(color=color, dash="dot", width=1.2),
                )
            )
        if show_range:
            fig.add_trace(
                go.Scatter(
                    x=block["rank"],
                    y=block.high,
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    legendgroup=model,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=block["rank"],
                    y=block.low,
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor=_rgba(color, 0.10),
                    showlegend=False,
                    legendgroup=model,
                    hoverinfo="skip",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=block["rank"],
                y=block["mean"],
                mode="lines",
                name=line_name(model),
                meta=line_metadata(model),
                legendgroup=model,
                line=dict(color=color, width=2.5),
                hovertemplate="n=%{x}<br>%{y:.4f}<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_xaxes(
        title="Random search iterations"
        + (" · chấm = default" if log_x else " (0 = default)"),
        type="log" if log_x else "linear",
    )
    if log_x:
        positive = frame.loc[frame["rank"].gt(0), "rank"]
        if not positive.empty:
            first, last = int(positive.min()), int(positive.max())
            ticks = sorted(
                {
                    first,
                    last,
                    *[
                        n
                        for n in [1, 2, 5, 10, 20, 50, 100, 200, 400]
                        if first <= n <= last
                    ],
                }
            )
            fig.update_xaxes(
                tickmode="array", tickvals=ticks, ticktext=[str(n) for n in ticks]
            )
    theme(fig, "Normalized test score")
    if title is not None:
        fig.update_layout(
            title=dict(text=title, x=0.5, xanchor="center", font=dict(color="#111111")),
            margin=dict(t=80),
        )
    return fig


def benchmark_grid(frames):
    """Copy the saved curves into a 2×2 layout; never extend a shorter budget."""
    from plotly.subplots import make_subplots

    if len(frames) != 4:
        raise ValueError("Lưới Benchmark cần đúng bốn nhóm dữ liệu")
    titles = [
        benchmark_panel_title(name, frame, include_group=False)
        for name, frame in frames.items()
    ]
    grid = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=titles,
        horizontal_spacing=0.10,
        vertical_spacing=0.29,
    )
    grid.update_annotations(font=dict(size=14, color="#111111"))
    for index in [0, 2]:
        name, frame = list(frames.items())[index]
        heading = benchmark_panel_title(name, frame).split("<br>", 1)[0]
        grid.add_annotation(
            text=heading,
            x=0,
            y=grid.layout.annotations[index].y + 0.10,
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="bottom",
            showarrow=False,
            font=dict(size=15, color="#111111"),
        )
    seen = set()
    for index, frame in enumerate(frames.values()):
        row, column = index // 2 + 1, index % 2 + 1
        if frame.empty:
            continue
        panel = benchmark_chart(frame, log_x=True)
        for trace in panel.data:
            if trace.showlegend is not False:
                trace.showlegend = trace.name not in seen
                seen.add(trace.name)
            grid.add_trace(trace, row=row, col=column)
        axis = panel.layout.xaxis.to_plotly_json()
        axis["title"] = "Number of random search iterations"
        grid.update_xaxes(**axis, row=row, col=column)
        grid.update_yaxes(title_text="Normalized test score", row=row, col=column)
    grid.update_layout(
        template="plotly_white",
        height=740,
        hovermode="x unified",
        font=dict(family="Arial, sans-serif", size=12),
        margin=dict(t=90, b=80, l=55, r=15),
        legend=dict(orientation="h", y=-0.18, groupclick="togglegroup"),
    )
    return grid


def confusion_chart(matrix):
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Dự đoán 0", "Dự đoán 1"],
            y=["Thật 0", "Thật 1"],
            colorscale="Blues",
            text=matrix,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig.update_layout(
        template="plotly_white", height=260, margin=dict(t=10, b=20, l=15, r=15)
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def _rgba(color, alpha):
    return (
        "rgba("
        + ",".join(str(int(color[i : i + 2], 16)) for i in [1, 3, 5])
        + f",{alpha})"
    )
