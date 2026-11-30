import unittest

from src.baselines.strategies import FixedPriceStrategy
from src.environment.pricing_env import PricingEnvironment
from src.evaluation.comparison import _run_strategy_episode
from src.evaluation.evaluate import _run_greedy_episode
from src.evaluation.eval_summary_export import build_eval_summary
from src.evaluation.env_visualization import collect_episode_data


class FixedPolicy:
    def select_action(self, state, epsilon=0.0):
        return 2


class EvaluationSeedTests(unittest.TestCase):
    def test_exported_summary_preserves_seed_metadata(self):
        summary = build_eval_summary({"seed": 73, "avg_reward": 1.5})

        self.assertEqual(summary["seed"], 73)

    def test_legacy_summary_without_seed_uses_null_metadata(self):
        summary = build_eval_summary({"avg_reward": 1.5})

        self.assertIsNone(summary["seed"])

    def test_visualization_collection_uses_seeded_environment_transitions(self):
        env = PricingEnvironment(horizon=5, initial_inventory=20, demand_noise=0)
        strategy = FixedPriceStrategy(action=0)

        first = collect_episode_data(strategy, env, max_steps=5, n_episodes=2, seed=11)
        second = collect_episode_data(strategy, env, max_steps=5, n_episodes=2, seed=11)

        self.assertEqual(first, second)
        self.assertEqual(first["prices"], [[10.0], [10.0]])
        self.assertEqual(first["demands"], [[90.0], [90.0]])
        self.assertEqual(first["occupancy"], [[1.0], [1.0]])
        self.assertEqual(first["revenues"], [[200.0], [200.0]])

    def test_greedy_evaluation_repeats_with_same_episode_seed(self):
        env = PricingEnvironment(horizon=20, initial_inventory=100, demand_noise=10)
        agent = FixedPolicy()

        first = _run_greedy_episode(agent, env, max_steps=20, seed=17)
        second = _run_greedy_episode(agent, env, max_steps=20, seed=17)

        self.assertEqual(first, second)

    def test_comparison_episode_repeats_with_same_episode_seed(self):
        env = PricingEnvironment(horizon=20, initial_inventory=100, demand_noise=10)
        strategy = FixedPriceStrategy(action=2)

        first = _run_strategy_episode(strategy, env, max_steps=20, seed=29)
        second = _run_strategy_episode(strategy, env, max_steps=20, seed=29)

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
