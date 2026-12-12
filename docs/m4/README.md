# Member 4: MaskablePPO

MaskablePPO is implemented in `src/agents/ppo/` and uses sb3-contrib. The implementation and experiment scripts support the project's discrete 80-action POMDP, exact prerequisite masking, five training/evaluation profiles, and cached evaluation.

## Run

```powershell
python -m experiments.train_ppo --help
python -m experiments.compare_dqn_ppo
python -m experiments.run_ablations --monitor-only --episodes 200
python -m experiments.robustness_study --help
python -m experiments.tune_ppo --help
python -m pytest tests/m4 -q
```

## Documentation and results

- [PPO methodology](PPO_METHODOLOGY.md)
- [DQN/PPO comparison](COMPARISON_REPORT.md)
- [Ablation report](ABLATION_REPORT.md)
- [Robustness report](ROBUSTNESS_REPORT.md)
- [Hyperparameters](hyperparameters.md)
- [Hyperparameter summary](hyperparameter_summary.md)
- [Progress-monitor handoff](PROGRESS_MONITOR_HANDOFF.md)

PPO checkpoints and result artifacts are under `results/m4/`. Mixed-seed checkpoints 0 and 1 are available; seeds 2–4 were not uploaded and are not recreated.
