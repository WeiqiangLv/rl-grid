# Gymnasium PPO IEEE39 Load-Shedding Result

This run repeats the IEEE 39-bus load-shedding experiment with:

- Environment: `src/environments/PowerDynSimEnvDef_v8.py`
- RL API: Gymnasium
- RL algorithm/library: Stable-Baselines3 PPO
- Action space: continuous load shedding on buses `Bus504`, `Bus507`, `Bus518`
- Seed: `19`
- Training steps: `5,000`
- Learning rate: `3e-4`
- PPO network: MLP `[256, 256]`

Command:

```bash
python examples/IEEE39_load_shedding/train_ieee39_load_shedding_ppo_gymnasium.py \
  --total-timesteps 5000 \
  --eval-episodes 5 \
  --n-steps 256 \
  --batch-size 64 \
  --java-port 25154 \
  --eval-java-port 25155
```

Evaluation callback checkpoints:

| Timesteps | Mean Reward | Mean Episode Length |
| ---: | ---: | ---: |
| 1,000 | -10,438.39 | 42.0 |
| 2,000 | -6,314.70 | 65.2 |
| 3,000 | -6,573.01 | 65.2 |
| 4,000 | -4,382.01 | 76.8 |
| 5,000 | -8,474.73 | 53.6 |

Final deterministic evaluation episodes:

```text
[-10955.014983669244, 0.0, 0.0, -10309.239856320819, 0.0]
Mean: -4252.851
```

Artifacts:

- Final model: `gymnasium_ppo_runs/ieee39_ppo_seed19_steps5000_lr0.0003/models/final_model.zip`
- Best callback model: `gymnasium_ppo_runs/ieee39_ppo_seed19_steps5000_lr0.0003/models/best/best_model.zip`
- Monitor logs: `gymnasium_ppo_runs/ieee39_ppo_seed19_steps5000_lr0.0003/logs/`
- TensorBoard logs: `gymnasium_ppo_runs/ieee39_ppo_seed19_steps5000_lr0.0003/logs/tensorboard/`

Interpretation: the short 5,000-step run is enough to validate the Gymnasium
upgrade and PPO training loop. It is not enough to claim convergence; the README
already notes that production training should use much larger budgets such as
500,000 steps.
