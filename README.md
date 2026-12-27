# Inventory optimization with Double DQN

When should a store replenish stock for a busy weekend? This project compares a learned ordering policy with three tuned rules on the same simulated customers. It includes a trained checkpoint, a Gymnasium environment and an interactive scenario explorer.

![Profit and fill rate for 200 simulated demand paths](comparison.svg)

### Run without training

Use Python 3.12 in a new environment from this directory.

```sh
python -m venv .venv
# Windows PowerShell users can activate with .venv\Scripts\Activate.ps1
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py
python -m unittest -v
python -m streamlit run app.py
```

The dashboard compares two policies day by day. Change the scenario seed or demand multiplier, switch between profit, closing stock, orders and lost demand, or export both logs to CSV. The [checkpoint](policy.json) uses plain numeric arrays so inference needs no TensorFlow runtime.

### Results on 200 held-out paths

Every run spans 84 days. Profit, units lost and days with a shortage are averages per run. Fill rate is total units sold divided by total units requested across all runs.

| Policy | Profit | Lost units | Days with lost sales | Fill rate |
|---|---:|---:|---:|---:|
| Double DQN | 6,011.10 | 7.50 | 2.49 | 99.167% |
| Fixed lot | 5,647.86 | 10.04 | 2.46 | 98.885% |
| Order up to | 5,452.65 | 16.95 | 3.94 | 98.115% |
| Calendar | 6,134.30 | 10.77 | 3.88 | 98.803% |

Double DQN earned **6.4% more profit** than the fixed-lot rule. Its mean paired gain was 363.24 with a 95% paired bootstrap interval of 350.88 to 376.59. It lost fewer units but had slightly more days with a shortage. The calendar rule delivered the highest profit. It knows the exact weekly demand means, while the model observes weekday and inventory. The model achieved the highest fill rate. See [results](results.json) and [evaluation](evaluate.py).

### Environment and assumptions

- State contains on-hand units, tomorrow’s receipt and seven weekday indicators. The store starts with 20 units and 8 in transit. Orders range from 0 to 32 in steps of 4 and arrive two days after placement.
- Daily demand follows a Poisson distribution with weekday means of 6, 6, 8, 8, 13, 19 and 15. Each policy sees an identical demand path for each seed.
- Each sale contributes 8 after unit purchase cost. Daily carrying cost is 0.7 per remaining unit, each lost sale costs 5 and each nonempty order costs 5. Capacity is 80. Discarded units cost 4 each.
- The task continues across the 84-day evaluation boundary. No backorders, salvage value or end-of-window liquidation are modelled. Demand multipliers in the app stress all policies without retuning.

### Reproduce training

On Linux CPU, install `python -m pip install -r requirements-train.txt`, then run `python train.py` and `python evaluate.py`. Training replaces the checkpoint. Numerical results can vary by hardware and TensorFlow build.

[Training](train.py) uses a 48/32-unit dense network, epsilon-greedy exploration, replay with 24,000 transitions, a target update every 400 steps and a discount of 0.93. Online Q values select actions and the delayed network evaluates them. Rewards are divided by 40 for training. The environment is truncated at 84 days, so the final update bootstraps.

Training uses seeds 0–449. Validation uses 2000–2023 to select a checkpoint every 25 episodes and tune the three baselines. The saved checkpoint was selected at episode 375. The fixed rule orders 12 at inventory position 48 or below. The order-up-to target is 51. The calendar rule targets three days of expected demand plus 9 units. Evaluation uses seeds 5000–5199. The [tests](test_store.py) cover lead times, demand pairing, lost sales, capacity, invalid actions, accounting and report reproduction.
