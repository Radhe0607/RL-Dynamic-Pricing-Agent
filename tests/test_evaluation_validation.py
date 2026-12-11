import unittest

from src.evaluation.evaluate import run_evaluation


class EvaluationInputValidationTests(unittest.TestCase):
    def test_requires_a_positive_integer_episode_count_before_loading_checkpoint(self):
        for n_episodes in (0, -1, 1.5, True):
            with self.subTest(n_episodes=n_episodes):
                with self.assertRaisesRegex(
                    ValueError, "n_episodes must be a positive integer"
                ):
                    run_evaluation("missing-checkpoint.pt", n_episodes=n_episodes)


if __name__ == "__main__":
    unittest.main()
