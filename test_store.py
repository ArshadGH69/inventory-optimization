import json
import unittest
import numpy as np
from gymnasium.utils.env_checker import check_env
from evaluate import ROOT, policies, evaluate
from store import Store, episode, fixed, metrics


class InventoryTests(unittest.TestCase):
    def test_environment(self):
        check_env(Store(), skip_render_check=True)

    def test_two_day_delivery(self):
        env = Store(3)
        env.reset(seed=7)
        env.orders[:] = 0
        env.due = 0
        env.step(2)
        self.assertEqual((env.stock, env.due), (20, 8))
        env.step(0)
        self.assertEqual(env.stock, 28)

    def test_costs_and_lost_sales(self):
        env = Store(1)
        env.reset(seed=3)
        env.orders[0] = 23
        _, reward, terminated, truncated, row = env.step(1)
        self.assertEqual(reward, 8 * 20 - 5 * 3 - 5)
        self.assertEqual(row["lost"], 3)
        self.assertTrue(truncated and not terminated)
        self.assertEqual(env.stock, 8)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_invalid_action(self):
        env = Store()
        env.reset()
        with self.assertRaises(ValueError):
            env.step(9)

    def test_capacity(self):
        env = Store()
        env.reset()
        env.stock, env.due, env.orders[0] = 79, 8, 0
        _, _, _, _, row = env.step(0)
        self.assertEqual((env.stock, row["overflow"]), (80, 7))

    def test_demand_is_paired(self):
        runs = [episode(fixed(20, lot), 37) for lot in [8, 28]]
        self.assertEqual(*[[r["demand"] for r in run] for run in runs])

    def test_checkpoint_and_balance(self):
        policy = policies(json.loads((ROOT / "policy.json").read_text()))["Double DQN"]
        for row in episode(policy, 5055):
            self.assertEqual(row["sold"] + row["lost"], row["demand"])
            self.assertEqual(row["sold"] + row["closing"], row["opening"])

    def test_fill_rate_weighting(self):
        result = metrics(np.array([[0, 1, 1, 1], [0, 0, 9, 0]], dtype=float))
        self.assertEqual(result["fill_rate"], 90.)

    def test_reproduce_report(self):
        data = json.loads((ROOT / "policy.json").read_text())
        self.assertEqual(evaluate(data), json.loads((ROOT / "results.json").read_text()))


if __name__ == "__main__":
    unittest.main()
