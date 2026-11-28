"""Preserve paper denominators and expose the PDF catalog without inflating scope."""

import json
import unittest
from io import StringIO
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from demo import evidence as E, inventory as I, live as L
from demo.progress_estimates import (
    BUDGET_COLUMN,
    CASE_COLUMN,
    all_estimates,
    benchmark_breakdown,
)


class ProgressBreakdown(unittest.TestCase):
    def test_model_subrows_reconcile_parent_counts_and_keep_two_denominators(self):
        details = benchmark_breakdown()
        expected = {
            "numeric_hpo": (39058, 39600, 42000),
            "numeric_neural_hpo": (4729, 52800, 56000),
            "categorical_hpo": (28508, 28800, 28800),
            "hgbt": (9600, 9600, 9600),
            "categorical_neural_hpo": (8416, 38400, 38400),
        }
        catalog = E.csv("reproduce/results/coverage.csv").set_index("key")
        for row in details:
            count, local_target, paper_target = expected[row["key"]]
            item = row["estimate"]
            self.assertEqual(item["numerator"], count)
            self.assertEqual(catalog.loc[row["key"], "reference"], local_target)
            self.assertEqual(item["denominator"], paper_target)
            self.assertAlmostEqual(item["percent"], 100 * count / paper_target)
            self.assertIn(f"{count:,}/{local_target:,}", row["completed"])
            self.assertIn(f"{100 * count / local_target:.2f}%", row["completed"])
            self.assertEqual(item["case_denominator"], paper_target // 400)
        parent = all_estimates()["Figure 1"]
        self.assertEqual(
            sum(d["estimate"]["numerator"] for d in details), parent["numerator"]
        )
        self.assertEqual(
            sum(d["estimate"]["denominator"] for d in details), parent["denominator"]
        )
        scope = I.paper_scope()
        self.assertTrue(scope.Paper.is_unique)
        self.assertEqual(len(scope.loc[scope.Paper.str.startswith("Figure 1 · ")]), 5)

    def test_larger_paper_scope_never_relabels_catalog_percent_as_paper_completion(
        self,
    ):
        original = E.csv

        def extra_dataset(path):
            frame = original(path)
            if path == "figures/figure_01.csv":
                mask = frame.panel.eq("numerical_classification_medium")
                frame.loc[mask, "datasets"] += 1
            return frame

        with patch.object(E, "csv", side_effect=extra_dataset):
            numeric = benchmark_breakdown()[0]
        self.assertEqual(numeric["estimate"]["denominator"], 36 * 3 * 400)
        self.assertIn("98.63%", numeric["completed"])
        self.assertLess(numeric["estimate"]["percent"], 93)

    def test_app_keeps_existing_columns_detail_and_catalog_percent_without_training(
        self,
    ):
        with patch.object(L, "run", side_effect=AssertionError("Unexpected training")):
            app = AppTest.from_file(
                str(E.ROOT / "demo/app.py"), default_timeout=30
            ).run()
            app.radio(key="page").set_value("Tiến độ theo paper").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            table = app.dataframe[0].value
            self.assertEqual(
                list(table),
                ["Paper", "Hạng mục", CASE_COLUMN, BUDGET_COLUMN, "Đã thực hiện"],
            )
            numeric_id = "Figure 1 · Numeric · Tree-based RF/GBT/XGB"
            numeric = table.set_index("Paper").loc[numeric_id]
            self.assertEqual(numeric[BUDGET_COLUMN], "≈ 93.00%")
            self.assertIn("98.63%", numeric["Đã thực hiện"])
            self.assertEqual(
                table.set_index("Paper").loc["Figure 4b", CASE_COLUMN], "100.00%"
            )
            self.assertEqual(
                table.set_index("Paper").loc["Figure 4b", BUDGET_COLUMN], "≈ 5.00%"
            )
            app.selectbox(key="scope_detail").set_value(numeric_id).run()
            self.assertFalse(app.exception)
            text = " ".join(element.value for element in app.markdown)
            self.assertIn("42,000", text)
            self.assertIn("39,600", text)
            catalog = next(d.value for d in app.dataframe if "Độ phủ (%)" in d.value)
            reference = I.coverage()
            pd.testing.assert_frame_equal(catalog, reference)
            self.assertEqual(
                catalog.set_index("Hạng mục").loc[
                    "Categorical · HPO HGBT", "Độ phủ (%)"
                ],
                100,
            )
            exported = pd.read_csv(StringIO(I.paper_scope().to_csv(index=False)))
            self.assertEqual(
                exported.set_index("Paper").loc[numeric_id, "Ngân sách tham chiếu"],
                42000,
            )
            app.radio(key="progress_mode").set_value("Hình & phụ lục").run()
            self.assertFalse(app.exception)
            self.assertEqual(
                sum(app.dataframe[0].value.ID.str.startswith("Figure ")), 40
            )

    def test_reproduce_refresh_does_not_change_saved_training_totals(self):
        audit = json.loads((E.DATA / "reproduce_audit.json").read_bytes())
        coverage = E.csv("reproduce/results/coverage.csv").set_index("key")
        self.assertEqual(audit["model_fits"], 0)
        for name, count in audit["final_hpo_counts"].items():
            self.assertEqual(coverage.loc[name, "complete"], count)
        overview = I.paper_scope().set_index("Paper").loc["Figure 1", "Đã thực hiện"]
        self.assertIn("từng model / cân bằng", overview)


if __name__ == "__main__":
    unittest.main()
