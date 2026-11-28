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
