"""Offline summaries of saved repeat groups; no model or training imports."""

import math

import numpy as np
import pandas as pd

from src import analysis as A

MAIN_MODELS = {
    "RandomForest",
    "GradientBoostingTree",
    "XGBoost",
    "MLP",
    "Resnet",
    "FT Transformer",
    "SAINT",
}
KINDS = ("numeric", "categorical")
TASKS = ("classification", "regression")
KEYS = ["data__keyword", "model_name", "candidate"]


def validate_groups(groups):
    if groups.duplicated(KEYS).any():
        raise ValueError("Duplicate saved candidate")
    if not np.isfinite(groups[[A.VALID, A.TEST, "mean_time"]]).all().all():
        raise ValueError("Nonfinite saved score")
    if not groups.candidate.between(0, 400).all():
        raise ValueError("Candidate outside frozen HPO scope")
    if not groups.completed_repeats.gt(0).all():
        raise ValueError("Incomplete repeat group")
    if not groups.hp.eq(np.where(groups.candidate.eq(0), "default", "random")).all():
        raise ValueError("Incorrect default/random label")


def summarize(groups):
    """Keep one common dataset cohort, let each model stop at its real budget.

    Default-first, R MT19937 seed0, 15 shuffles, first validation tie wins,
    equal dataset weights, original quantile normalization. The common-budget
    view is an exact prefix of these curves. No missing candidate is padded.
    """
    validate_groups(groups)
    stream = A.r_random_stream(0)
    output, panels = [], []
    for kind in KINDS:
        for task in TASKS:
            data = groups.loc[groups.data_kind.eq(kind) & groups.task_type.eq(task)]
            names = MAIN_MODELS | (
                {"HistGradientBoostingTree"} if kind == "categorical" else set()
            )
            counts = data.groupby([A.TASK, A.MODEL]).candidate.agg(
                lambda s: (0 in set(s), len(s) - int(0 in set(s)))
            )
            eligible = []
            for dataset, block in data.groupby(A.TASK):
                if set(block[A.MODEL]) == names and all(
                    default and random > 0 for default, random in counts.loc[dataset]
                ):
                    eligible.append(dataset)
            if not eligible:
                raise ValueError("No balanced dataset cohort: " + kind + "/" + task)
            data = data.loc[data[A.TASK].isin(eligible)].reset_index(drop=True)
            data = A.normalize(
                data,
                quantile=0.1 if task == "classification" else 0.5,
                clip_test=task == "regression",
            )
            if not np.isfinite(data[[A.VALID, A.TEST]]).all().all():
                raise ValueError("Degenerate normalization")
            pairs = data.groupby([A.MODEL, A.TASK], sort=True).indices
            budgets = {
                model: min(
                    len(rows) - 1 for (name, _), rows in pairs.items() if name == model
                )
                for model in sorted(names)
            }
            common = min(budgets.values())
            validation, test = data[A.VALID].to_numpy(), data[A.TEST].to_numpy()
            default = data.candidate.eq(0).to_numpy()
            samples: dict[str, list[list[float]]] = {
                model: [] for model in sorted(names)
            }
            for _ in range(15):
                draws = A.uniform(stream, len(data))
                by_model: dict[str, list[np.ndarray]] = {
                    model: [] for model in sorted(names)
                }
                for (model, _), rows in pairs.items():
                    if len(np.unique(draws[rows])) != len(rows):
                        raise ValueError("Tied random ranks need explicit R audit")
                    order = rows[np.argsort(draws[rows], kind="stable")]
                    order = np.r_[rows[default[rows]], order[~default[order]]]
                    order = order[: budgets[model] + 1]
                    ranks = np.arange(len(order))
                    selected, _ = A.selected_curve(
                        ranks, validation[order], test[order], ranks
                    )
                    by_model[model].append(selected)
                for model, curves in by_model.items():
                    assert len(curves) == len(eligible)
                    samples[model].append(
                        [math.fsum(values) / len(eligible) for values in zip(*curves)]
                    )
            for model, distribution in samples.items():
                for rank, values in enumerate(zip(*distribution)):
                    output.append(
                        dict(
                            hpo_budget=rank,
                            model_name=model,
                            min_test=min(values),
                            max_test=max(values),
                            mean_test=math.fsum(values) / 15,
                            group=kind,
                            task=task,
                            datasets=len(eligible),
                        )
                    )
            panels.append(
                dict(
                    group=kind,
                    task=task,
                    datasets=len(eligible),
                    eligible_tasks=sorted(eligible),
                    common_budget=common,
                    model_budgets=budgets,
                    bottlenecks=[m for m, b in budgets.items() if b == common],
                    candidate_groups=len(data),
                )
            )
    return pd.DataFrame(output), panels
