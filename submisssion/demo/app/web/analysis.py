"""Original HPO aggregation and validation-first selection, without training."""

import numpy as np
import pandas as pd

MODEL = "model_name"
TASK = "data__keyword"
VALID = "mean_val_score"
TEST = "mean_test_score"

ALIASES = {
    "rf_c": "RandomForest", "rf_r": "RandomForest",
    "gbt_c": "GradientBoostingTree", "gbt_r": "GradientBoostingTree",
    "xgb_c": "XGBoost", "xgb_r": "XGBoost",
    "hgbt_c": "HistGradientBoostingTree", "hgbt_r": "HistGradientBoostingTree",
    "ft_transformer": "FT Transformer", "ft_transformer_regressor": "FT Transformer",
    "rtdl_resnet": "Resnet", "rtdl_resnet_regressor": "Resnet",
    "rtdl_mlp": "MLP", "rtdl_mlp_regressor": "MLP", "saint": "SAINT",
}

def r_random_stream(seed):
    """R's default MT19937 state initialization and one word per runif draw."""
    state = seed & 0xFFFFFFFF
    for _ in range(50):
        state = (69069 * state + 1) & 0xFFFFFFFF
    words = np.empty(625, dtype=np.uint32)
    for index in range(len(words)):
        state = (69069 * state + 1) & 0xFFFFFFFF
        words[index] = state
    random = np.random.RandomState()
    random.set_state(("MT19937", words[1:], 624, 0, 0.0))
    return random

def uniform(stream, size):
    values = stream.randint(0, 2**32, size=size, dtype=np.uint32) / 2**32
    # R excludes the two endpoints of the unit interval.
    return np.where(values == 0, 0.5 / (2**32 - 1), values)

def eligible(data):
    data = data.loc[data["mean_time"].notna()].copy()
    data[MODEL] = data[MODEL].replace(ALIASES)
    return data.reset_index(drop=True)

def normalize(data, quantile=None, baseline=None, clip_test=False):
    data = data.copy()
    for column in (VALID, TEST):
        group = data.groupby(TASK, dropna=False)[column]
        floor = group.transform("quantile", q=quantile) if quantile is not None else baseline
        data[column] = (data[column] - floor) / (group.transform("max") - floor)
    if clip_test:
        data[TEST] = data[TEST].clip(lower=0)
    return data

def selected_curve(ranks, validation, test, targets):
    """Replicate cummax, first validation tie, and LOCF on rank-ordered inputs."""
    if len(ranks) == 0:
        return np.full(len(targets), np.nan), 1
    past_best = np.r_[-np.inf, np.maximum.accumulate(validation)[:-1]]
    accepted = (validation > past_best) & ~np.isnan(test)
    retained_ranks, retained_scores = ranks[accepted], test[accepted]
    if not len(retained_ranks):
        return np.full(len(targets), np.nan), 1
    indexes = np.searchsorted(retained_ranks, targets, side="right") - 1
    result = np.where(indexes >= 0, retained_scores[indexes], np.nan)
    rank_zero_weight = 1
    if len(ranks) > 1 and ranks[0] == ranks[1] == 0 and targets[0] == 0:
        # The analysis groups duplicate defaults by rank 0 after forward fill.
        zero = ranks == 0
        marked = np.cumsum(accepted[zero]) - 1
        valid = marked >= 0
        rank_zero_weight = int(valid.sum())
        result[0] = retained_scores[marked[valid]].mean() if rank_zero_weight else np.nan
    return result, rank_zero_weight

def random_search(data, conditions=(), *, seed=0, shuffles=15, default_first=True,
                  match_tasks=False, rank=None, stream=None):
    data = data.reset_index(drop=True)
    keys = (MODEL, TASK, *conditions)
    needed = data[list(keys)]
    if needed.isna().any().any():
        raise ValueError("Missing model, task or experimental condition")
    groups = data.groupby(list(keys), sort=True).indices
    valid = data[VALID].to_numpy(float)
    test = data[TEST].to_numpy(float)
    default = data["hp"].eq("default").to_numpy()
    if default_first and data["hp"].isna().any():
        raise ValueError("Missing default/random indicator")
    limits = {}
    if match_tasks:
        for key, rows in groups.items():
            count = int(np.count_nonzero(~np.isnan(valid[rows])))
            limits[key[1]] = min(limits.get(key[1], count), count)

    # Complete the same model/task/condition grid as tidyr::complete.
    levels = [sorted(data[key].unique()) for key in keys]
    grid = pd.MultiIndex.from_product(levels, names=keys).to_frame(index=False)
    grid_rows = {key: i for i, key in enumerate(grid.itertuples(index=False, name=None))}
    maximum = max(limits.values()) if match_tasks else max(len(g) for g in groups.values())
    targets = np.arange(0 if default_first else 1, maximum + 1) if rank is None else np.array([rank])
    stream = r_random_stream(seed) if stream is None else stream
    frames = []
    for shuffle in range(1, shuffles + 1):
        draws = uniform(stream, len(data))
        result = np.full((len(grid), len(targets)), np.nan)
        weight = np.ones_like(result, dtype=int)
        observed_ranks = set()
        for key, rows in groups.items():
            order = np.argsort(draws[rows], kind="stable")
            ranks = np.empty(len(rows), dtype=int)
            ranks[order] = np.arange(1, len(rows) + 1)
            if default_first:
                ranks[default[rows]] = 0
            order = np.argsort(ranks, kind="stable")
            if match_tasks:
                order = order[ranks[order] <= limits[key[1]]]
            ranks, indexes = ranks[order], rows[order]
            observed_ranks.update(ranks)
            row = grid_rows[key]
            result[row], weight[row, 0] = selected_curve(ranks, valid[indexes], test[indexes], targets)
        present = np.isin(targets, list(observed_ranks))
        if not present.any():
            continue
        table = grid.loc[grid.index.repeat(int(present.sum()))].reset_index(drop=True)
        table["rank"] = np.tile(targets[present], len(grid))
        table["shuffle"] = shuffle
        table["score"] = result[:, present].ravel()
        table["weight"] = weight[:, present].ravel()
        frames.append(table)
    if not frames:
        raise ValueError(f"Requested rank is absent from the published search ({rank})")
    return pd.concat(frames, ignore_index=True)

def bands(sample, by, lower=0, upper=1):
    group = sample.groupby(list(by), sort=True, dropna=False)["score"]
    return group.agg(mean="mean", count="count").join(
        group.quantile([lower, upper]).unstack().set_axis(["low", "high"], axis=1)
    ).reset_index()

def across_tasks(search, by, skip_missing):
    keys = list(by)
    groups = search.groupby(keys, sort=True, dropna=False)
    if "weight" in search:
        weighted = search.assign(weighted_score=search["score"] * search["weight"],
                                 available=search["weight"].where(search["score"].notna(), 0))
        sums = weighted.groupby(keys, sort=True, dropna=False)[["weighted_score", "available"]].sum()
        means = (sums["weighted_score"] / sums["available"]).rename("score")
    else:
        means = groups["score"].mean()
    if not skip_missing:
        means = means.where(groups["score"].count() == groups.size())
    return means.reset_index()


import math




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
    if not np.isfinite(groups[[VALID, TEST, "mean_time"]]).all().all():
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
    stream = r_random_stream(0)
    output, panels = [], []
    for kind in KINDS:
        for task in TASKS:
            data = groups.loc[groups.data_kind.eq(kind) & groups.task_type.eq(task)]
            names = MAIN_MODELS | (
                {"HistGradientBoostingTree"} if kind == "categorical" else set()
            )
            counts = data.groupby([TASK, MODEL]).candidate.agg(
                lambda s: (0 in set(s), len(s) - int(0 in set(s)))
            )
            eligible = []
            for dataset, block in data.groupby(TASK):
                if set(block[MODEL]) == names and all(
                    default and random > 0 for default, random in counts.loc[dataset]
                ):
                    eligible.append(dataset)
            if not eligible:
                raise ValueError("No balanced dataset cohort: " + kind + "/" + task)
            data = data.loc[data[TASK].isin(eligible)].reset_index(drop=True)
            data = normalize(
                data,
                quantile=0.1 if task == "classification" else 0.5,
                clip_test=task == "regression",
            )
            if not np.isfinite(data[[VALID, TEST]]).all().all():
                raise ValueError("Degenerate normalization")
            pairs = data.groupby([MODEL, TASK], sort=True).indices
            budgets = {
                model: min(
                    len(rows) - 1 for (name, _), rows in pairs.items() if name == model
                )
                for model in sorted(names)
            }
            common = min(budgets.values())
            validation, test = data[VALID].to_numpy(), data[TEST].to_numpy()
            default = data.candidate.eq(0).to_numpy()
            samples: dict[str, list[list[float]]] = {
                model: [] for model in sorted(names)
            }
            for _ in range(15):
                draws = uniform(stream, len(data))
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
                    selected, _ = selected_curve(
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
