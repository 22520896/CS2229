"""Family labels change presentation, never the plotted scientific values."""

import unittest

import numpy as np
import pandas as pd

from demo import evidence as E
from demo.benchmark_ui import source_frames
from demo.charts import benchmark_chart, mechanism_chart
from demo.model_groups import DNN, FAMILIES, TAG_COLORS, TREE, line_name


class ModelGroupLabels(unittest.TestCase):
    def test_model_families_cover_every_existing_model_and_escape_text(self):
        self.assertEqual(
            {m for m, group in FAMILIES.items() if group == TREE},
            {
                "RandomForest",
                "GradientBoostingTree",
                "XGBoost",
                "HistGradientBoostingTree",
            },
        )
        self.assertEqual(
            {m for m, group in FAMILIES.items() if group == DNN},
            {"MLP", "Resnet", "FT Transformer", "SAINT"},
        )
        for model, group in FAMILIES.items():
            self.assertIn("[" + group + "]", line_name(model))
            self.assertIn(TAG_COLORS[group], line_name(model))
        self.assertEqual(len(set(TAG_COLORS.values())), 2)
        self.assertFalse(set(TAG_COLORS.values()) & set(E.COLORS.values()))
        self.assertEqual(line_name("<unknown>", "a&b"), "&lt;unknown&gt; · a&amp;b")

    def test_all_saved_mechanism_coordinates_and_model_colors_are_unchanged(self):
        for mechanism in ["rotation", "noise_features", "target_smoothing"]:
            frame = E.mechanism_series(mechanism)
            before = frame.copy(deep=True)
            plot = mechanism_chart(frame, mechanism, normalized=True)
            for trace, ((model, source), rows) in zip(
                plot.data, frame.groupby(["model", "source"], sort=False)
            ):
                rows = rows.sort_values("x")
                np.testing.assert_array_equal(trace.x, rows.x)
                np.testing.assert_array_equal(trace.y, rows.score)
                self.assertEqual(trace.line.color, E.COLORS[model])
                self.assertEqual(
                    trace.meta, {"model": model, "family": FAMILIES[model]}
                )
                self.assertIn("[" + FAMILIES[model] + "]", trace.name)
                self.assertIn(source, trace.name)
            pd.testing.assert_frame_equal(frame, before)

    def test_paper_and_reproduce_benchmark_coordinates_and_legend_groups_stay_raw(self):
        for source in ["Paper", "Reproduce"]:
            for frame in source_frames(source).values():
                before = frame.copy(deep=True)
                plot = benchmark_chart(frame, log_x=True)
                lines = [t for t in plot.data if t.showlegend is not False]
                self.assertEqual(len(lines), frame.model.nunique())
                for trace in lines:
                    model = trace.meta["model"]
                    rows = frame.loc[
                        frame.model.eq(model) & frame["rank"].gt(0)
                    ].sort_values("rank")
                    np.testing.assert_array_equal(trace.x, rows["rank"])
                    np.testing.assert_array_equal(trace.y, rows["mean"])
                    self.assertEqual(trace.legendgroup, model)
                    self.assertIn("[" + FAMILIES[model] + "]", trace.name)
                pd.testing.assert_frame_equal(frame, before)


if __name__ == "__main__":
    unittest.main()
