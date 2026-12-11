# Member 6 - SHAP Feature Deletion Evaluation

## Evaluation configuration

- Policy: trained Double DQN
- Explanation: SHAP action explanation
- Ablation: replace the five highest-ranked SHAP features with their background mean values
- Action mask: held fixed during ablation
- Monitor: disabled (`use_monitor=False`)
- Episode seed: 11

## Results by profile

| Profile | Decisions | Changed | Unchanged | Change rate |
|---|---:|---:|---:|---:|
| mixed | 60 | 56 | 4 | 93.33% |
| careless | 60 | 55 | 5 | 91.67% |
| fast | 60 | 50 | 10 | 83.33% |
| forgetful | 60 | 48 | 12 | 80.00% |
| slow | 60 | 48 | 12 | 80.00% |

## Overall results

- Total decisions: **300**
- Changed actions: **257**
- Unchanged actions: **43**
- Overall action change rate: **85.67%**

## Interpretation and limitations

The action change rate measures how sensitive the DQN policy's selected actions are to replacing the highest-ranked SHAP features with their background mean values under the tested conditions.

This is perturbation-based sensitivity analysis, not causal evidence. Mean replacement can create unrealistic feature combinations, and correlated features may affect the measured importance. Each profile is evaluated with one episode seed in this run; multi-seed evaluation is needed to assess robustness.
