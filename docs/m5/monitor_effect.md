# Progress Monitor Effect

Monitor-on and monitor-off results are merged on `model`, `trained_profile`, and `test_profile`. Source files:

- `results/m5/population_summary.csv`
- `results/m5/without_monitor/population_summary.csv`

| Policy | Test profile | Forced revisions/episode | Learning gain on | Learning gain off |
|---|---|---:|---:|---:|
| baseline_fixed_path:baseline | careless | 2.38 | 0.048 | 0.046 |
| baseline_fixed_path:baseline | fast | 3.88 | 0.055 | 0.048 |
| baseline_fixed_path:baseline | forgetful | 3.64 | 0.050 | 0.046 |
| baseline_fixed_path:baseline | mixed | 3.40 | 0.050 | 0.047 |
| baseline_fixed_path:baseline | slow | 3.14 | 0.042 | 0.041 |
| baseline_greedy:baseline | careless | 0.18 | 0.096 | 0.096 |
| baseline_greedy:baseline | fast | 0.84 | 0.158 | 0.158 |
| baseline_greedy:baseline | forgetful | 0.72 | 0.084 | 0.084 |
| baseline_greedy:baseline | mixed | 0.54 | 0.117 | 0.117 |
| baseline_greedy:baseline | slow | 0.28 | 0.044 | 0.044 |
| baseline_random:baseline | careless | 0.00 | 0.126 | 0.126 |
| baseline_random:baseline | fast | 0.00 | 0.205 | 0.205 |
| baseline_random:baseline | forgetful | 0.00 | 0.123 | 0.123 |
| baseline_random:baseline | mixed | 0.00 | 0.146 | 0.146 |
| baseline_random:baseline | slow | 0.00 | 0.058 | 0.058 |
| baseline_rule_based:baseline | careless | 0.02 | 0.177 | 0.177 |
| baseline_rule_based:baseline | fast | 0.44 | 0.323 | 0.334 |
| baseline_rule_based:baseline | forgetful | 0.06 | 0.162 | 0.160 |
| baseline_rule_based:baseline | mixed | 0.16 | 0.214 | 0.215 |
| baseline_rule_based:baseline | slow | 0.04 | 0.038 | 0.038 |
| dqn:careless | careless | 0.00 | 0.153 | 0.153 |
| dqn:careless | fast | 0.02 | 0.283 | 0.283 |
| dqn:careless | forgetful | 0.08 | 0.143 | 0.143 |
| dqn:careless | mixed | 0.04 | 0.192 | 0.192 |
| dqn:careless | slow | 0.12 | 0.049 | 0.051 |
| dqn:fast | careless | 0.02 | 0.171 | 0.171 |
| dqn:fast | fast | 0.04 | 0.315 | 0.315 |
| dqn:fast | forgetful | 0.02 | 0.156 | 0.156 |
| dqn:fast | mixed | 0.06 | 0.213 | 0.212 |
| dqn:fast | slow | 0.12 | 0.046 | 0.045 |
| dqn:forgetful | careless | 0.02 | 0.167 | 0.167 |
| dqn:forgetful | fast | 0.06 | 0.272 | 0.272 |
| dqn:forgetful | forgetful | 0.00 | 0.146 | 0.146 |
| dqn:forgetful | mixed | 0.00 | 0.182 | 0.182 |
| dqn:forgetful | slow | 0.04 | 0.039 | 0.039 |
| dqn:mixed | careless | 0.04 | 0.143 | 0.143 |
| dqn:mixed | fast | 0.07 | 0.273 | 0.272 |
| dqn:mixed | forgetful | 0.05 | 0.134 | 0.134 |
| dqn:mixed | mixed | 0.07 | 0.177 | 0.178 |
| dqn:mixed | slow | 0.07 | 0.051 | 0.051 |
| dqn:slow | careless | 0.06 | 0.112 | 0.114 |
| dqn:slow | fast | 0.10 | 0.176 | 0.176 |
| dqn:slow | forgetful | 0.06 | 0.111 | 0.112 |
| dqn:slow | mixed | 0.02 | 0.131 | 0.132 |
| dqn:slow | slow | 0.06 | 0.065 | 0.064 |
| ppo:mixed | careless | 0.04 | 0.158 | 0.158 |
| ppo:mixed | fast | 0.50 | 0.223 | 0.222 |
| ppo:mixed | forgetful | 0.09 | 0.150 | 0.150 |
| ppo:mixed | mixed | 0.20 | 0.160 | 0.160 |
| ppo:mixed | slow | 0.02 | 0.060 | 0.060 |

## Interpretation

The monitor acts as a safety net. It intervenes most for weak, non-adaptive policies such as fixed path and rarely for trained RL policies, which already revisit weak topics. The reported gains are small and the differences in this table are not presented as statistically significant unless a confidence interval supports a clear separation.
