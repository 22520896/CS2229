"""Extend model coverage using the pinned transforms and unchanged model fits."""

import pandas as pd

from demo.upstream.core import transforms as T

REMOVAL_POLICY = "selected-models-on-both-branches-v1"


def selected_removal(data, levels, models, seeds, parts, fit_score):
    """Compute one RF ranking per seed; apply each selected model to each branch."""
    if not parts or not set(parts).issubset({"kept", "removed"}):
        raise ValueError("Chọn ít nhất một nhánh train hợp lệ.")
    rows = []
    for seed in seeds:
        order = T.rf_importance_order(data.X_train, data.y_train, seed)
        for fraction in levels:
            kept, removed = T.remove_least_important(
                data.X_train, data.X_test, order, fraction
            )
            for part, (train, test) in [("kept", kept), ("removed", removed)]:
                if part not in parts or train.shape[1] == 0:
                    continue
                for model in models:
                    result = fit_score(
                        model, train, data.y_train, test, data.y_test, seed
                    )
                    rows.append(
                        dict(
                            model=model,
                            fraction=fraction,
                            seed=seed,
                            trained_on=part,
                            n_features=train.shape[1],
                            test_acc=result["test_acc"],
                        )
                    )
    return pd.DataFrame(
        rows,
        columns=["model", "fraction", "seed", "trained_on", "n_features", "test_acc"],
    )
