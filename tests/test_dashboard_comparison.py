import unittest

from app import _build_comparison_df


class DashboardComparisonTests(unittest.TestCase):
    def test_reads_wrapped_and_legacy_comparison_exports(self):
        strategies = {
            "DQN Agent": {
                "total_revenue": 82.5,
                "avg_reward": 41.25,
                "occupancy_rate": 0.5,
                "avg_selling_price": 27.5,
            }
        }
        for payload in (strategies, {"seed": 42, "strategies": strategies}):
            with self.subTest(payload=payload):
                rows = _build_comparison_df(payload)
                self.assertEqual(rows["Strategy"].tolist(), ["DQN Agent"])
                self.assertEqual(rows["Total Revenue (£)"].tolist(), [82.5])
                self.assertEqual(rows["Occupancy Rate (%)"].tolist(), [50.0])

    def test_missing_export_has_no_measured_comparison_rows(self):
        for payload in (None, {}, {"strategies": {}}, {"metadata": {"seed": 42}}):
            with self.subTest(payload=payload):
                self.assertTrue(_build_comparison_df(payload).empty)
