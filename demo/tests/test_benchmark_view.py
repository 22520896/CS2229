"""Saved scientific curves stay unchanged when switching single/grid layouts."""

import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from demo import evidence as E
from demo.benchmark_ui import ALL_PANELS, PANELS, source_frames
from demo.charts import benchmark_chart, benchmark_grid


def coordinates(trace):
    return trace.name, np.asarray(trace.x).tolist(), np.asarray(trace.y).tolist()


class BenchmarkViews(unittest.TestCase):
    def test_grid_preserves_all_curves_and_the_actual_budgets(self):
        for source in ["Paper", "Reproduce"]:
            with self.subTest(source=source):
                frames = source_frames(source)
                originals = {
                    key: frame.copy(deep=True) for key, frame in frames.items()
                }
                grid = benchmark_grid(frames)
                self.assertEqual(
                    [annotation.text for annotation in grid.layout.annotations[:4]],
                    [
                        f"<b>{name.split(' · ')[1].capitalize()}</b> "
                        f"({int(frame.datasets.iloc[0])} datasets)"
                        for name, frame in frames.items()
                    ],
                )
                self.assertEqual(
                    [annotation.text for annotation in grid.layout.annotations[4:]],
                    [
                        "<b>Only numerical features</b>",
                        "<b>Both numerical and categorical features</b>",
                    ],
                )
                for index, (name, frame) in enumerate(frames.items()):
                    axis = "x" + (str(index + 1) if index else "")
                    actual = [
                        coordinates(trace) for trace in grid.data if trace.xaxis == axis
                    ]
                    expected = [
                        coordinates(trace)
                        for trace in benchmark_chart(frame, log_x=True).data
                    ]
                    self.assertEqual(actual, expected)
                    pd.testing.assert_frame_equal(frame, originals[name])
                    layout_axis = "xaxis" + (str(index + 1) if index else "")
                    self.assertEqual(grid.layout[layout_axis].type, "log")
                    self.assertEqual(
                        int(grid.layout[layout_axis].tickvals[-1]),
                        int(frame["rank"].max()),
                    )
                legend = [
                    trace.name for trace in grid.data if trace.showlegend is not False
                ]
                self.assertEqual(len(legend), len(set(legend)))

    def test_paper_and_reproduce_switch_in_all_and_single_views(self):
        app = AppTest.from_file(str(E.ROOT / "demo/app.py"), default_timeout=30).run()
        for source in ["Paper", "Reproduce"]:
            app.radio(key="bench_source").set_value(source).run()
            for selection in [ALL_PANELS, *PANELS]:
                app.selectbox(key="bench_panel").set_value(selection).run()
                self.assertFalse(app.exception, source + selection + str(app.exception))
                self.assertFalse(app.error)
                self.assertEqual(len(app.get("plotly_chart")), 1)
                table = app.dataframe[0].value
                self.assertEqual(
                    table.panel.nunique(), 4 if selection == ALL_PANELS else 1
                )
        app.multiselect(key="bench_reproduce_models").set_value([]).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 0)
        self.assertTrue(app.info)

    def test_model_absent_from_numeric_panels_does_not_create_fake_curves(self):
        frames = source_frames("Reproduce")
        filtered = {
            name: frame.loc[frame.model.eq("HistGradientBoostingTree")]
            for name, frame in frames.items()
        }
        grid = benchmark_grid(filtered)
        self.assertTrue(all(trace.xaxis in {"x3", "x4"} for trace in grid.data))
        self.assertIn("Không có model đã chọn", grid.layout.annotations[0].text)


if __name__ == "__main__":
    unittest.main()
