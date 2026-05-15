# Using PPO + Gymnasium in the Original RLGC IEEE39 Experiment

## Goal

The original RLGC project demonstrates adaptive emergency control for a power
grid using reinforcement learning. The README experiment trains an agent for
IEEE 39-bus load shedding with the original OpenAI Gym API and older RL
libraries such as OpenAI Baselines / Stable-Baselines.

For the upgrade, I kept the original simulator, grid case files, dynamic
configuration, and load-shedding task, then replaced the outdated RL interface
and algorithm stack with:

- **Gymnasium** for the environment API
- **Stable-Baselines3 PPO** for the RL algorithm
- **PyTorch-backed training** instead of the original TensorFlow 1.x stack

The purpose was not to rewrite the power-system simulator. The important test
was whether AI/RL/simulation knowledge could transfer into the power-grid
domain while preserving the original experiment’s simulator semantics.

## Original Experiment Path

The README points to the IEEE 39-bus load-shedding example:

```bash
cd RLGC/examples/IEEE39_load_shedding/
python trainIEEE39LoadSheddingAgent_discrete_action.py
```

That original script uses:

- `PowerDynSimEnvDef_v7.PowerDynSimEnv`
- OpenAI Gym’s older `reset()` / `step()` API
- OpenAI Baselines DQN for the discrete-action experiment
- TensorFlow 1.x dependencies
- The same InterPSS/RLGC Java simulator launched through Py4J

The later SAC examples in the repository also use the old
`stable_baselines` package, which is the TensorFlow-era predecessor of
Stable-Baselines3.

## What I Preserved

I preserved the original domain experiment setup:

- **Simulator:** `lib/RLGCJavaServer1.0.0_rc.jar`
- **Case files:**
  - `testData/IEEE39/IEEE39bus_multiloads_xfmr4_smallX_v30.raw`
  - `testData/IEEE39/IEEE39bus_3AC.dyr`
- **Dynamic simulation config:**
  - `testData/IEEE39/json/IEEE39_dyn_config.json`
- **Load-shedding RL task:**
  - `testData/IEEE39/json/IEEE39_RL_loadShedding_3motor_continuous.json`
- **Observation design:** voltage magnitude history and action status from the
  Java simulator
- **Action buses:** `Bus504`, `Bus507`, `Bus518`
- **Java/Py4J simulator loop:** Python still sends actions to the Java
  simulator and receives observations/rewards from InterPSS

In other words, the grid-control problem remains the original RLGC problem; the
RL framework and algorithm are the upgraded parts.

## Gymnasium Environment Upgrade

The newest environment file, `src/environments/PowerDynSimEnvDef_v8.py`, was
updated from the old Gym API to the Gymnasium API.

Old Gym style:

```python
obs = env.reset()
obs, reward, done, info = env.step(action)
```

New Gymnasium style:

```python
obs, info = env.reset(seed=seed)
obs, reward, terminated, truncated, info = env.step(action)
done = terminated or truncated
```

Key implementation changes:

- Replaced `import gym` with `import gymnasium as gym`
- Replaced `from gym import spaces` with `from gymnasium import spaces`
- Updated `reset()` to accept `seed` and `options`
- Returned `(observation, info)` from `reset()`
- Returned `(observation, reward, terminated, truncated, info)` from `step()`
- Converted observations and continuous action spaces to `float32`, which is
  the expected dtype for current SB3/Gymnasium workflows
- Added `close()` so SB3 wrappers can cleanly shut down the Java gateway
- Added a compatibility fallback for older Java jars that do not expose
  `getNumOfContingencyCandidates()`

## PPO Training Script

I added a new experiment script:

```text
examples/IEEE39_load_shedding/train_ieee39_load_shedding_ppo_gymnasium.py
```

This script builds the same IEEE39 continuous load-shedding environment, wraps
it with Stable-Baselines3’s `Monitor`, and trains a PPO agent:

```python
model = PPO(
    "MlpPolicy",
    train_env,
    learning_rate=3e-4,
    n_steps=256,
    batch_size=64,
    gamma=0.99,
    seed=19,
    device="cpu",
    policy_kwargs={"net_arch": [256, 256]},
)
```

Why PPO:

- PPO is a strong, modern baseline for continuous-control tasks.
- It is stable and widely used in current RL benchmarking.
- It works cleanly with Gymnasium through Stable-Baselines3.
- It is easier to present and reproduce than more specialized off-policy
  algorithms when the first goal is framework modernization.

## Running the Upgraded Experiment

Install the modern dependencies:

```bash
pip install -r requirements-gymnasium.txt
```

Run the 5,000-step validation experiment:

```bash
python examples/IEEE39_load_shedding/train_ieee39_load_shedding_ppo_gymnasium.py \
  --total-timesteps 5000 \
  --eval-episodes 5 \
  --n-steps 256 \
  --batch-size 64
```

For a paper-scale run, increase the budget:

```bash
python examples/IEEE39_load_shedding/train_ieee39_load_shedding_ppo_gymnasium.py \
  --total-timesteps 500000 \
  --eval-episodes 10
```

## Real-Machine Run

I ran the upgraded PPO experiment on the local machine with the real Java/Py4J
simulator. This was not a mock environment.

The completed 5,000-step run produced:

- Final model:
  `examples/IEEE39_load_shedding/gymnasium_ppo_runs/ieee39_ppo_seed19_steps5000_lr0.0003/models/final_model.zip`
- Best callback model:
  `examples/IEEE39_load_shedding/gymnasium_ppo_runs/ieee39_ppo_seed19_steps5000_lr0.0003/models/best/best_model.zip`
- Monitor logs:
  `examples/IEEE39_load_shedding/gymnasium_ppo_runs/ieee39_ppo_seed19_steps5000_lr0.0003/logs/`
- TensorBoard logs:
  `examples/IEEE39_load_shedding/gymnasium_ppo_runs/ieee39_ppo_seed19_steps5000_lr0.0003/logs/tensorboard/`

Evaluation callback checkpoints:

| Timesteps | Mean Reward | Mean Episode Length |
| ---: | ---: | ---: |
| 1,000 | -10,438.39 | 42.0 |
| 2,000 | -6,314.70 | 65.2 |
| 3,000 | -6,573.01 | 65.2 |
| 4,000 | -4,382.01 | 76.8 |
| 5,000 | -8,474.73 | 53.6 |

Final deterministic evaluation rewards:

```text
[-10955.014983669244, 0.0, 0.0, -10309.239856320819, 0.0]
Mean: -4252.851
```

## Interpretation

The short 5,000-step run validates that the modernization works end to end:

- The Gymnasium environment starts correctly.
- PPO can interact with the real InterPSS/RLGC Java simulator.
- The model trains, checkpoints, evaluates, and saves.
- The Java gateways shut down cleanly after training.

The result should be treated as a functional validation, not a final scientific
claim. The original README notes that meaningful training should use much larger
budgets, such as 500,000 timesteps. A longer run should be used for a final
meeting or paper-level comparison.

## Interview Summary

The important transfer-learning story is:

1. I did not need prior power-grid project experience to identify the RL
   abstraction boundary.
2. I preserved the domain simulator and experiment configuration.
3. I upgraded the RL-facing environment contract to Gymnasium.
4. I replaced the outdated TensorFlow-era training stack with Stable-Baselines3
   PPO.
5. I verified the change with a real simulator run and saved reproducible
   artifacts.

This demonstrates that RL/simulation engineering skills can transfer into a new
domain when the environment boundary, action space, observation space, reward
signal, and reproducibility path are handled carefully.
