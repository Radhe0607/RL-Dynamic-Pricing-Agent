import math
import unittest

from src.environment.pricing_env import PricingEnvironment


class PricingEnvironmentValidationTests(unittest.TestCase):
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
