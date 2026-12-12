# Results Analysis

This document analyzes only the checked-in evidence in `results/m3/summary_seeds.md`, `results/m4/comparison/comparison_summary.json`, `docs/m5/population_results.md`, `results/m4/ablations/`, and `results/m4/robustness/`. It is a standalone analysis and not the final project report.

## Cross-method comparison

On the shared mixed-student test set, Double DQN cumulative reward is **24.20 ± 2.65** and MaskablePPO is **21.23 ± 4.38** across five training seeds, according to `results/m4/comparison/comparison_summary.json`. The PPO-minus-DQN Welch test gives **p = 0.153**, so the reward difference is not statistically significant. The 95% intervals overlap and the evidence does not establish that one agent is better.

The rule-based baseline has the highest learning gain on the mixed test students: **0.182**, compared with DQN **0.155** and PPO **0.140**. The comparison summary in `results/m4/comparison/comparison_summary.json` and the profile table in `docs/m5/population_results.md` support this result. DQN is only modestly above random-valid reward: DQN has **24.20** versus random-valid **21.32**. Deterministic PPO is close to random-valid at **21.23** versus **21.32**. Stochastic PPO reaches **27.53 ± 2.87** in an exploratory post-hoc evaluation of the same five final checkpoints with `deterministic=False`; this result is described as exploratory in `docs/m4/COMPARISON_REPORT.md`, not as the prespecified deterministic comparison.

No policy reaches mean true mastery 0.8 within 60 steps. `steps_to_mastery` is 60 for DQN and PPO, and `mastery_reach_rate` is 0. This is also reported in `docs/m4/COMPARISON_REPORT.md`. Consequently, these metrics do not discriminate among policies in the final 20-topic episodes.

## Results per profile

The population results in `docs/m5/population_results.md` show the following normalized learning gains:

| Profile | DQN mixed | PPO mixed | Fixed path | Random | Greedy | Rule-based |
|---|---:|---:|---:|---:|---:|---:|
| Fast | 0.273 ± 0.010 | 0.223 ± 0.012 | 0.055 ± 0.004 | 0.205 ± 0.018 | 0.158 ± 0.014 | 0.323 ± 0.028 |
| Slow | 0.051 ± 0.005 | 0.060 ± 0.008 | 0.042 ± 0.004 | 0.058 ± 0.011 | 0.044 ± 0.010 | 0.038 ± 0.012 |
| Forgetful | 0.134 ± 0.008 | 0.150 ± 0.011 | 0.050 ± 0.003 | 0.123 ± 0.011 | 0.084 ± 0.009 | 0.162 ± 0.017 |
| Careless | 0.143 ± 0.007 | 0.158 ± 0.010 | 0.048 ± 0.003 | 0.126 ± 0.011 | 0.096 ± 0.012 | 0.177 ± 0.019 |
| Mixed | 0.177 ± 0.014 | 0.160 ± 0.017 | 0.050 ± 0.004 | 0.146 ± 0.020 | 0.117 ± 0.019 | 0.214 ± 0.038 |

The slow-student profile is the weakest point for learned policies. The mixed DQN population result is 0.051 ± 0.005 learning gain and PPO is 0.060 ± 0.008. Fixed path is 0.042 ± 0.004 and random is 0.058 ± 0.011; the learned slow-profile result is therefore close to or below simple baselines. The rule-based policy is particularly unsuitable for slow students and has only 0.038 ± 0.012 gain with very high frustration.

Fast students are the profile where all policies gain the most. Rule-based has the highest mean gain (0.323), followed by DQN (0.273) and PPO (0.223). Forgetful and careless profiles favor rule-based or PPO by point estimate, while fixed path remains low.

## Likely reasons

These explanations are hypotheses; they are supported only where repository evidence exists.

### 20 topics within a 60-step horizon

The environment has 20 topics and a 60-step episode. This makes the mean true-mastery threshold 0.8 difficult to reach and leaves every policy at the horizon in the common mixed comparison. It can explain why `steps_to_mastery` and `mastery_reach_rate` have no separating power.

### Reward terms versus normalized learning gain

The reward combines mastery gain, first-mastery bonus, time cost, challenge violation, and prerequisite violation. It is not identical to normalized learning gain. The robustness report (`results/m4/robustness/reward_hacking_diagnostics.csv` and `docs/m4/ROBUSTNESS_REPORT.md`) reports a Spearman correlation of **0.82** between reward and true learning gain across 180 pooled episodes. This is evidence that the reward is generally aligned, but the correlation is dominated by between-policy differences and does not establish that maximizing reward always maximizes normalized gain.

### Training budget

The PPO sample-efficiency table in `results/m4/comparison/comparison_summary.json` rises from cumulative reward 3.35 at 10k steps to 21.23 at about 200k steps. The 200k PPO curve is not a plateau in all visible training panels, and `docs/m4/COMPARISON_REPORT.md` reports the sample-efficiency result. This supports the hypothesis that 200k steps leaves some further PPO improvement underexplored; it does not prove a higher asymptote.

### Knowledge-tracer prior

The environment starts with a calibrated tracer prior. Cold-start evidence in `docs/m5/cold_start.md` shows that a default 0.55 prior outperforms a 0.00 belief for the evaluated mixed DQN seed-zero checkpoint: early gain is 0.035 versus 0.030 and full gain is 0.155 versus 0.130. This supports the hypothesis that belief initialization and state-estimate quality affect POMDP recommendations. It is not evidence that a different prior will improve every learner or policy.

### Domain knowledge in the rule-based policy

The rule-based baseline directly encodes weak-topic targeting and challenge-band behavior. It reaches mixed learning gain 0.182 and is higher than DQN 0.155 and PPO 0.140. This is consistent with direct domain knowledge providing a strong inductive bias in a relatively short, constrained episode. The baseline also has high frustration on careless and slow profiles, so stronger learning gain does not imply uniformly better learner experience.

## Improvement ideas

1. Extend the 60-step horizon or evaluate additional checkpoint milestones to test whether learned policies improve on the 20-topic completion task.
2. Add profile-stratified training and curricula for slow and forgetful students rather than relying on mixed-only training.
3. Rebalance reward terms or report a learning-gain-weighted objective if the final goal is mastery rather than cumulative reward.
4. Continue PPO training beyond 200k steps and compare additional seeds if the checkpoint and compute budget permit.
5. Improve state representation and tracer calibration, especially retention and forgetting estimates that may affect policy decisions.
6. Replace or tune epsilon and replay settings for DQN based on multiple seeds.
7. Use the rule-based policy as a warm-start or behavior-cloning reference, while controlling its frustration and retention costs.
8. Evaluate stochastic and deterministic PPO as separate decision strategies and preserve the exploratory result as post-hoc.

## Limitations

- Only five mixed DQN training seeds and two uploaded mixed PPO final checkpoints are available. PPO seeds 2–4 are missing from the repository.
- Per-profile DQN checkpoints have one training seed each, so profile-specific claims should not be interpreted as multi-seed results.
- The population studies and ablations use simulated students, not real classroom students.
- The PPO ablations and robustness studies are pilot-size experiments with few seeds or small budgets.
- Confidence intervals in the population CSVs are over evaluation episodes rather than independently trained policies.
- The 60-step horizon prevents most policies from reaching the mean true-mastery threshold, making mastery-reach metrics low-power.
