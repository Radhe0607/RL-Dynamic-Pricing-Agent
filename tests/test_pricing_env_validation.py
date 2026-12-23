import math
import unittest

from src.environment.pricing_env import PricingEnvironment


class PricingEnvironmentValidationTests(unittest.TestCase):
    def test_requires_positive_integer_horizon_and_inventory(self):
        for field in ("horizon", "initial_inventory"):
            for value in (0, -1, 1.5, True):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(
                        ValueError, rf"{field} must be a positive integer"
                    ):
                        PricingEnvironment(**{field: value})

    def test_rejects_non_finite_demand_noise_at_construction(self):
        for demand_noise in (math.nan, math.inf, -math.inf):
            with self.subTest(demand_noise=demand_noise):
                with self.assertRaisesRegex(
                    ValueError, "demand_noise must be finite and non-negative"
                ):
                    PricingEnvironment(demand_noise=demand_noise)

    def test_rejects_negative_demand_noise(self):
        with self.assertRaisesRegex(
            ValueError, "demand_noise must be finite and non-negative"
        ):
            PricingEnvironment(demand_noise=-0.1)

    def test_accepts_zero_demand_noise(self):
        env = PricingEnvironment(demand_noise=0)
        env.reset(seed=7)
        _, _, _, _, info = env.step(2)

        self.assertEqual(info["demand"], 45)


if __name__ == "__main__":
    unittest.main()
