# Member 4 - MaskablePPO, comparison, ablations, robustness

Code: `src/agents/ppo/{agent,policy,envs}.py`; scripts `experiments/{train_ppo,compare_dqn_ppo,run_ablations,robustness_study,tune_ppo}.py` (+ `m4_common.py`); tests `tests/m4/`.
Results: `results/m4/{checkpoints,logs,comparison,ablations,robustness,hyperparameters}` (Member 3's `results/m3` is only read).

## Run (single CPU; every long script is resumable with `--time-budget SECONDS`, just re-run it)
```bash
pip install -r requirements.txt
python -m experiments.train_ppo --steps 200000 --seeds 0 1 2 3 4            # main runs (~4.5 min each)
python -m experiments.compare_dqn_ppo                                       # DQN (M3 checkpoints) vs PPO, test students
python -m experiments.run_ablations --steps 50000 --seeds 0 1 2             # A mask, C forgetting (B blocked)
python -m experiments.robustness_study --part hacking                       # reward hacking diagnostics
python -m experiments.robustness_study --part sparse --steps 50000 --seeds 0 1 2
python -m experiments.robustness_study --part bkt --seeds 0 1 2             # needs the 200k PPO runs
python -m experiments.tune_ppo --steps 30000 --seeds 0 1                    # validation-set sweep
python -m pytest tests/m1 tests/m2 tests/m3 tests/m4
```
Interface: `PPOPolicy(model).predict(obs, mask) -> int` (same as Member 2's baselines and Member 3's `DQNPolicy`).

## Documents
`PPO_METHODOLOGY.md` (report Section 1) - `COMPARISON_REPORT.md`, `ABLATION_REPORT.md`, `ROBUSTNESS_REPORT.md`, `hyperparameters.md` (report Section 2) - `PROGRESS_MONITOR_HANDOFF.md` (what Member 5 must supply).

## Known limitations / open items
* Budgets are reduced for ablations (50k steps, 3 seeds), sparse reward (50k, 3 seeds), BKT sweep (3 seeds, 100 students) and tuning (30k, 2 seeds): treat as pilots.
* DQN has no intermediate-budget evaluation (not saved by Member 3, ~35 min/seed to retrain).
* PPO "200k" runs stop at 200,704 steps (updates every 1024 steps). Resumed runs restore weights and optimiser but not the RNG stream.
* Ablation B is blocked on Member 5. `mastery_reach_rate` is 0 and `steps_to_mastery` is 60 for all policies.
