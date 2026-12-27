"""A single item with two-day lead time, lost sales and a known weekly calendar."""
import gymnasium as gym
import numpy as np

RATES = np.array([6., 6., 8., 8., 13., 19., 15.])
LOTS = np.arange(0, 33, 4)
LIMIT = 80
DAYS = 84


class Store(gym.Env):
    """Decide after today's receipt, before today's demand is revealed."""
    metadata = {"render_modes": []}

    def __init__(self, horizon=DAYS, scale=1.0):
        if horizon <= 0 or scale <= 0:
            raise ValueError("horizon and demand multiplier must be positive")
        self.horizon, self.scale = horizon, scale
        self.action_space = gym.spaces.Discrete(len(LOTS))
        self.observation_space = gym.spaces.Box(0., 1., (9,), dtype=np.float32)

    def _observe(self):
        obs = np.zeros(9, np.float32)
        obs[:2] = self.stock / LIMIT, self.due / LOTS[-1]
        obs[2 + self.day % 7] = 1
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.day, self.stock, self.due = 0, 20, 8
        rates = np.resize(RATES, self.horizon) * self.scale
        self.orders = self.np_random.poisson(rates)
        return self._observe(), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("use an index into LOTS")
        if self.day >= self.horizon:
            raise RuntimeError("reset the environment after the horizon")
        order, demand = int(LOTS[action]), int(self.orders[self.day])
        sold = min(demand, self.stock)
        left, missed = self.stock - sold, demand - sold
        overflow = max(0, left + self.due - LIMIT)
        # Unit margin already includes purchase cost. Disposal costs apply at receipt.
        profit = 8 * sold - 0.7 * left - 5 * missed - 5 * (order > 0) - 4 * overflow
        info = dict(day=self.day + 1, opening=self.stock, due=self.due, ordered=order,
                    demand=demand, sold=sold, lost=missed, closing=left,
                    overflow=overflow, profit=profit)
        self.stock, self.due = left + self.due - overflow, order
        self.day += 1
        return self._observe(), float(profit), False, self.day == self.horizon, info


def fixed(point, lot):
    """Order a fixed quantity when the inventory position reaches the threshold."""
    index = LOTS.tolist().index(lot)
    return lambda env: index if env.stock + env.due <= point else 0


def target(level):
    """Round an order-up-to rule to the nearest allowed lot."""
    return lambda env: int(np.argmin(abs(LOTS - (level - env.stock - env.due))))


def episode(policy, seed, scale=1.0, horizon=DAYS):
    env = Store(horizon, scale)
    env.reset(seed=seed)
    rows = []
    for _ in range(horizon):
        _, _, _, _, info = env.step(policy(env))
        rows.append(info)
    return rows


def totals(policy, seeds, scale=1.0):
    rows = []
    for seed in seeds:
        run = episode(policy, int(seed), scale)
        rows.append([sum(day["profit"] for day in run), sum(day["lost"] for day in run),
                     sum(day["demand"] for day in run), sum(day["lost"] > 0 for day in run)])
    return np.asarray(rows)


def metrics(results):
    profit, lost, demand, days = results.T
    return dict(profit=round(profit.mean(), 2), lost_units=round(lost.mean(), 2),
                stockout_days=round(days.mean(), 2),
                fill_rate=round(100 * (1 - lost.sum() / demand.sum()), 3) if demand.sum() else 100.)


def q_policy(weights):
    """Run the trained dense network using only NumPy and the Gymnasium environment."""
    layers = [np.asarray(a, dtype=np.float32) for a in weights]

    def policy(env):
        x = env._observe()
        for idx in range(0, len(layers), 2):
            x = x @ layers[idx] + layers[idx + 1]
            if idx + 2 < len(layers):
                x = np.maximum(x, 0)
        return int(np.argmax(x))
    return policy


def calendar(buffer):
    """Order up to the next three days' expected demand plus safety stock."""
    def decide(env):
        expected = sum(RATES[(env.day + k) % 7] for k in range(3))
        return int(np.argmin(abs(LOTS - (expected + buffer - env.stock - env.due))))
    return decide
