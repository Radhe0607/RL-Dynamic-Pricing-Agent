import unittest

from src.baselines.strategies import FixedPriceStrategy
from src.evaluation.comparison import compare_strategies, run_comparison


class ComparisonInputValidationTests(unittest.TestCase):
    def test_run_comparison_rejects_invalid_episode_count_before_loading_checkpoint(self):
        for n_episodes in (0, -1, 1.5, True):
            with self.subTest(n_episodes=n_episodes):
                with self.assertRaisesRegex(
                    ValueError, "n_episodes must be a positive integer"
                ):
                    run_comparison(
                        checkpoint_path="missing-checkpoint.pt",
                        n_episodes=n_episodes,
                    )

    def test_compare_strategies_requires_positive_integer_episode_and_step_counts(self):
        strategies = [FixedPriceStrategy(action=2)]
        for argument, value in (
            ("n_episodes", 0),
            ("n_episodes", 1.5),
            ("n_episodes", True),
            ("max_steps", 0),
            ("max_steps", 2.5),
            ("max_steps", True),
        ):
            with self.subTest(argument=argument, value=value):
                with self.assertRaisesRegex(
                    ValueError, rf"{argument} must be a positive integer"
                ):
                    compare_strategies(strategies, **{argument: value})


if __name__ == "__main__":
    unittest.main()
