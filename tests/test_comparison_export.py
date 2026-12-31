import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config.dqn_config import DQNConfig
from src.evaluation.comparison import run_comparison


class ComparisonExportTests(unittest.TestCase):
    def test_integer_counts_export_complete_results(self):
        for count_type in (int, np.int32, np.int64):
            with self.subTest(count_type=count_type.__name__):
                with tempfile.TemporaryDirectory() as directory:
                    results = run_comparison(
                        n_episodes=count_type(1),
                        cfg=DQNConfig(max_steps_per_episode=count_type(2)),
                        output_dir=directory,
                        seed=7,
                    )
                    output = Path(directory)
                    payload = json.loads(
                        (output / "comparison_results.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    self.assertEqual(payload["n_episodes"], 1)
                    self.assertEqual(payload["max_steps"], 2)
                    self.assertIs(type(payload["n_episodes"]), int)
                    self.assertIs(type(payload["max_steps"]), int)
                    self.assertEqual(payload["seed"], 7)
                    self.assertIsNone(payload["dqn_checkpoint"])
                    self.assertEqual(payload["strategies"], results)
                    self.assertEqual(len(results), 5)
                    with (output / "comparison_results.csv").open(
                        newline="", encoding="utf-8"
                    ) as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual(
                        {row["strategy"] for row in rows}, set(results)
                    )


if __name__ == "__main__":
    unittest.main()
