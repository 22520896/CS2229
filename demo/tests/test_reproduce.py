"""Independently replay saved score selection without fitting a model."""

import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from demo import evidence as E
from demo import reproduce_data as R
from demo.benchmark_ui import PANELS, source_frames
from demo.reproduce_analysis import summarize
from src.analysis import r_random_stream, uniform


class RefreshedBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = E.csv("demo/data/reproduce_groups.csv.gz")
        cls.groups["data__keyword"] = cls.groups.data__keyword.astype(str)
        cls.curves = E.csv("demo/data/reproduce_curves.csv")
        cls.audit = R.metadata()

    def test_pins_pool_counts_and_original_evidence(self):
        R.verify_sources()
        E.verify_sources()
        self.assertTrue(self.audit["passed"])
        self.assertEqual(self.audit["model_fits"], 0)
        self.assertEqual(self.audit["new_jobs"], 0)
        self.assertLess(self.audit["independent_old_R_parity_max_error"], 1e-12)
        self.assertEqual(self.audit["final_groups"], 90645)
        self.assertEqual(self.audit["added_full_repeat_groups"], 2373)
        for key, number in self.audit["final_hpo_counts"].items():
            coverage = E.csv("reproduce/results/coverage.csv").set_index("key")
            self.assertEqual(number, coverage.loc[key, "complete"])
        # These datasets are common to every model; they are not all57 settings.
        self.assertEqual([p["datasets"] for p in self.audit["panels"]], [4, 3, 5, 12])
        self.assertEqual(
            [p["common_budget"] for p in self.audit["panels"]], [2, 3, 29, 23]
        )

    def test_independent_validation_selection_at_every_saved_point(self):
        # Direct scalar validation selection, independent of the reducer's
        # normalize/selected_curve/band helpers. Only the previously R-tested
        # MT19937 stream is shared so shuffle orders are identical.
        stream = r_random_stream(0)
        reference = self.curves.set_index(
            ["group", "task", "model_name", "hpo_budget"]
        ).sort_index()
        for panel in self.audit["panels"]:
            kind, task = panel["group"], panel["task"]
            block = self.groups.loc[
                self.groups.data_kind.eq(kind) & self.groups.task_type.eq(task)
            ].reset_index(drop=True)
            block = block.copy()
            for _, indexes in block.groupby("data__keyword").groups.items():
                for column in ["mean_val_score", "mean_test_score"]:
                    values = block.loc[indexes, column].to_numpy()
                    floor = np.quantile(
                        values, 0.1 if task == "classification" else 0.5
                    )
                    scores = (values - floor) / (values.max() - floor)
                    if task == "regression" and column == "mean_test_score":
                        scores = np.maximum(0, scores)
                    block.loc[indexes, column] = scores
            selected = {model: [] for model in panel["model_budgets"]}
            pairs = list(block.groupby(["model_name", "data__keyword"]))
            validations = block.mean_val_score.to_numpy()
            tests = block.mean_test_score.to_numpy()
            for _ in range(15):
                draws = uniform(stream, len(block))
                by_model = {model: [] for model in selected}
                for (model, _), rows in pairs:
                    random_rows = rows.loc[rows.candidate.ne(0)]
                    order = [
                        *rows.index[rows.candidate.eq(0)],
                        *sorted(random_rows.index, key=lambda i: draws[i]),
                    ]
                    history, best, result = [], -math.inf, None
                    for index in order[: panel["model_budgets"][model] + 1]:
                        validation, test = validations[index], tests[index]
                        if validation > best:
                            best, result = validation, test
                        history.append(result)
                    by_model[model].append(history)
                for model, values in by_model.items():
                    selected[model].append(np.mean(values, axis=0))
            for model, values in selected.items():
                expected = reference.loc[kind, task, model]
                for column, actual in [
                    ("mean_test", np.mean(values, axis=0)),
                    ("min_test", np.min(values, axis=0)),
                    ("max_test", np.max(values, axis=0)),
                ]:
                    np.testing.assert_allclose(
                        expected[column], actual, rtol=1e-12, atol=1e-12
                    )

    def test_actual_budgets_have_no_padding_and_balanced_is_exact_prefix(self):
        for panel, metadata in zip(PANELS.values(), self.audit["panels"]):
            full, balanced = R.series(panel), R.series(panel, R.BALANCED)
            for model, rows in full.groupby("model"):
                budget = metadata["model_budgets"][model]
                self.assertEqual(rows["rank"].tolist(), list(range(budget + 1)))
                group = self.groups.loc[
                    self.groups.data_kind.eq(metadata["group"])
                    & self.groups.task_type.eq(metadata["task"])
                    & self.groups.model_name.eq(model)
                ]
                counts = group.groupby("data__keyword").candidate.nunique() - 1
                self.assertEqual(budget, counts.min())
                self.assertTrue(
                    rows["mean"].between(rows.low - 1e-12, rows.high + 1e-12).all()
                )
            expected = full.loc[full["rank"].le(metadata["common_budget"])].reset_index(
                drop=True
            )
            pd.testing.assert_frame_equal(balanced, expected)
        numeric = source_frames("Reproduce")["Numeric · classification"]
        self.assertEqual(numeric.loc[numeric.model.eq("SAINT"), "rank"].max(), 2)
        self.assertEqual(
            numeric.loc[numeric.model.eq("RandomForest"), "rank"].max(), 400
        )

    def test_corrupt_new_source_fails_without_breaking_paper(self):
        original = Path.read_bytes

        def changed(path):
            value = original(path)
            return (
                value + b"changed" if path == E.DATA / "reproduce_curves.csv" else value
            )

        with patch.object(Path, "read_bytes", changed):
            self.assertEqual(len(source_frames("Paper")), 4)
            with self.assertRaisesRegex(ValueError, "Reproduce"):
                source_frames("Reproduce")

    def test_duplicate_nonfinite_and_missing_groups_are_not_hidden(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize(pd.concat([self.groups, self.groups.iloc[:1]]))
        changed = self.groups.copy()
        changed.loc[0, "mean_test_score"] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            summarize(changed)
        # One missing SAINT random group must shorten the common budget.
        changed = self.groups.loc[
            ~(
                self.groups.data__keyword.eq("361062")
                & self.groups.model_name.eq("SAINT")
                & self.groups.candidate.eq(
                    self.groups.loc[
                        self.groups.data__keyword.eq("361062")
                        & self.groups.model_name.eq("SAINT"),
                        "candidate",
                    ].max()
                )
            )
        ]
        _, panels = summarize(changed)
        self.assertEqual(panels[0]["common_budget"], 1)


if __name__ == "__main__":
    unittest.main()
