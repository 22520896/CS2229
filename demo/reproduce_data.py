"""Presentation-only access to refreshed benchmark aggregates."""

import json

from demo import evidence as E

PER_MODEL = "Theo từng model"
BALANCED = "Cân bằng giữa các model"


def verify_sources():
    manifest = json.loads((E.DATA / "reproduce_manifest.json").read_bytes())
    names = {"reproduce_curves.csv", "reproduce_groups.csv.gz", "reproduce_audit.json"}
    if set(manifest["files"]) != names:
        raise ValueError("Invalid Reproduce manifest")
    for name, pin in manifest["files"].items():
        if E.source_hash(E.DATA / name) != pin:
            raise ValueError("Nguồn Reproduce không khớp: " + name)


def metadata():
    return json.loads((E.DATA / "reproduce_audit.json").read_bytes())


def series(panel, mode=PER_MODEL):
    verify_sources()
    if mode not in (PER_MODEL, BALANCED):
        raise ValueError("Unknown benchmark budget view")
    kind = "categorical" if panel.startswith("categorical") else "numeric"
    task = "regression" if "regression" in panel else "classification"
    frame = E.csv("demo/data/reproduce_curves.csv")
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
