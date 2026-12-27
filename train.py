"""Double DQN using replay, a delayed target network and validation checkpoints."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from store import Store, LOTS, fixed, target, calendar, q_policy, totals

ROOT = Path(__file__).parent
VALIDATION = range(2000, 2024)


def network():
    return tf.keras.Sequential([
        tf.keras.Input(shape=(9,)), tf.keras.layers.Dense(48, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dense(len(LOTS))
    ])


def tune_baselines():
    def choose(candidates, factory):
        return max(candidates, key=lambda p: totals(factory(*p), VALIDATION)[:, 0].mean())
    pair = choose([(s, q) for s in range(4, 81, 2) for q in range(4, 33, 4)], fixed)
    level, = choose([(v,) for v in range(12, 81)], target)
    safety, = choose([(v,) for v in range(0, 26)], calendar)
    return pair, level, safety


def fit(episodes=450):
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(42)
    online, delayed = network(), network()
    delayed.set_weights(online.get_weights())
    optimizer = tf.keras.optimizers.Adam(0.0015, clipnorm=5.)
    loss = tf.keras.losses.Huber()

    @tf.function
    def learn(states, actions, rewards, after):
        selected = tf.argmax(online(after), axis=1)
        future = tf.gather(delayed(after), selected, batch_dims=1)
        targets = rewards + 0.93 * future
        with tf.GradientTape() as tape:
            pred = tf.gather(online(states), actions, batch_dims=1)
            objective = loss(targets, pred)
        gradients = tape.gradient(objective, online.trainable_weights)
        optimizer.apply_gradients(zip(gradients, online.trainable_weights))

    store = Store()
    capacity, steps = 24000, 0
    states = np.empty((capacity, 9), np.float32)
    after = np.empty_like(states)
    actions = np.empty(capacity, np.int32)
    rewards = np.empty(capacity, np.float32)
    best, history = -np.inf, []
    for ep in range(episodes):
        obs, _ = store.reset(seed=ep)
        epsilon = max(0.065, 1 - ep / (episodes * 0.8))
        greedy = q_policy(online.get_weights())
        for day in range(store.horizon):
            action = rng.integers(len(LOTS)) if rng.random() < epsilon else greedy(store)
            new_obs, reward, _, _, _ = store.step(action)
            i = steps % capacity
            states[i], actions[i], rewards[i], after[i] = obs, action, reward / 40, new_obs
            steps += 1
            obs = new_obs
            # The 84-day horizon truncates an ongoing process. Bootstrap across it.
            if steps >= 800 and steps % 4 == 0:
                j = rng.integers(min(steps, capacity), size=128)
                learn(states[j], actions[j], rewards[j], after[j])
            if steps % 400 == 0:
                delayed.set_weights(online.get_weights())
        if (ep + 1) % 25 == 0:
            weights = online.get_weights()
            score = totals(q_policy(weights), VALIDATION)[:, 0].mean()
            history.append([ep + 1, round(float(score), 3)])
            print(history[-1], flush=True)
            if score > best:
                best, selected_epoch, saved = score, ep + 1, weights
    return dict(episodes=selected_epoch, weights=[a.tolist() for a in saved], history=history)


if __name__ == "__main__":
    checkpoint = fit()
    checkpoint["fixed"], checkpoint["target"], checkpoint["buffer"] = tune_baselines()
    (ROOT / "policy.json").write_text(json.dumps(checkpoint, separators=(",", ":")) + "\n")
