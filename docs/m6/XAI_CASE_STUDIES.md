# DQN XAI Case Studies

These decisions come from the saved JSON files in `results/m6/case_studies/`. Each file contains 60 explanation payloads generated with `seed=11`, `use_monitor=False`, and `run_deletion_test=True`.

## Case 1: Hard practice for a careless-profile student

**Source:** `results/m6/case_studies/careless_seed11.json`, step 2.

The state occurs early in the episode. Estimated mastery is 0.606 for Addition Whole Numbers and 0.550 for the remaining topics. Recent accuracy is 0.500 on all topics. Retention is 0.893 for Addition Whole Numbers and 0.000 for the remaining topics. Session step is 0.017, frustration is 0.000, and last activity is 0.250.

**Action:** Hard practice on Subtraction Whole Numbers.

| Q-head | Contribution |
|---|---:|
| mastery_gain | +1.863431 |
| challenge_fit | -0.212084 |
| time_cost | -0.169246 |
| **Total** | **+1.482101** |

Top 5 SHAP factors for action 6:

| Feature | SHAP value |
|---|---:|
| session_step | -0.185834 |
| retention[Addition and Subtraction Positive Decimals] | +0.125243 |
| retention[Order of Operations All] | -0.102608 |
| retention[Addition and Subtraction Integers] | -0.046263 |
| recent_acc[Subtraction Whole Numbers] | -0.046144 |

Changing `session_step` from 0.017 to 0.052 would change the greedy action from 6 to action 10. Replacing the five top SHAP features with background means changed action 6 to action 18.

**Interpretation:** The positive mastery-gain head and the early-session timing make a practice action plausible. The negative challenge-fit and time-cost heads show that difficulty and duration are not equally favorable. Retention and recent accuracy features have mixed effects, so the explanation reflects the model's sensitivity rather than a direct causal benefit.

## Case 2: Lesson for a slow-profile student

**Source:** `results/m6/case_studies/slow_seed11.json`, step 1.

The initial state is low information: all estimated mastery values are 0.550, all recent accuracy values are 0.500, all retention values are 0.000, session step is 0.000, and frustration is 0.000.

**Action:** Lesson on Addition Whole Numbers.

| Q-head | Contribution |
|---|---:|
| mastery_gain | +1.079619 |
| challenge_fit | -0.124421 |
| time_cost | -0.339249 |
| **Total** | **+0.615949** |

Top 5 SHAP factors for action 0:

| Feature | SHAP value |
|---|---:|
| session_step | -0.288250 |
| mastery_est[Addition Whole Numbers] | +0.058769 |
| retention[Addition and Subtraction Positive Decimals] | -0.033608 |
| retention[Addition and Subtraction Integers] | -0.022444 |
| recent_acc[Subtraction Whole Numbers] | -0.020189 |

Changing `mastery_est[Addition and Subtraction Integers]` from 0.550 to 0.589 would change the greedy action from 0 to action 1. Replacing the five top SHAP features with background means did not change action 0.

**Interpretation:** Starting with a root lesson is pedagogically defensible because the learner has no retention evidence and the mastery estimate is near the population prior. The deletion result is stable for this decision, although the counterfactual still shows that a small change in an observable prerequisite estimate can alter the policy.

## Case 3: Revision for a fast-profile student

**Source:** `results/m6/case_studies/fast_seed11.json`, step 34.

By step 34, estimated mastery is 0.757 for Finding Percents and 0.678 for Multiplication Fractions. Recent accuracy is 0.755 for Addition and Subtraction Integers and 0.455 for Subtraction Whole Numbers. Retention is 0.934 for Addition and Subtraction Integers, 0.893 for Finding Percents, and 0.000 for Multiplication and Division Integers. Session step is 0.550 and frustration is 0.000.

**Action:** Revision on Proportion.

| Q-head | Contribution |
|---|---:|
| mastery_gain | +3.065683 |
| challenge_fit | -0.102086 |
| time_cost | -0.172596 |
| **Total** | **+2.791002** |

Top 5 SHAP factors for action 75:

| Feature | SHAP value |
|---|---:|
| recent_acc[Addition and Subtraction Integers] | +0.228073 |
| retention[Addition and Subtraction Integers] | +0.194248 |
| retention[Multiplication and Division Integers] | +0.181197 |
| retention[Finding Percents] | +0.147894 |
| session_step | +0.123775 |

Changing `session_step` from 0.550 to 0.465 would change the greedy action from 75 to action 45. Replacing the five top SHAP features with background means changed action 75 to action 18.

**Interpretation:** The revision is consistent with a later-stage fast learner and with the positive mastery-gain head. The strong recent accuracy and retention features provide a more specific explanation than a generic lesson choice. The counterfactual and deletion results show that the timing and retention summary are important to this particular decision, but they do not establish causal educational effects.

## Deletion-test aggregate

| Profile | Decisions | Changed | Change rate |
|---|---:|---:|---:|
| mixed | 60 | 51 | 85.00% |
| careless | 60 | 55 | 91.67% |
| fast | 60 | 50 | 83.33% |
| forgetful | 60 | 48 | 80.00% |
| slow | 60 | 48 | 80.00% |
| **Total** | **300** | **252** | **84.00%** |

Source: `results/m6/deletion_summary.csv`.

The deletion test replaces the five top SHAP features with background means and re-queries the DQN policy. Its change rate measures perturbation sensitivity. It does not test causality, hidden student learning, or the effect of changing a feature in a real lesson.

The implemented XAI methods are DQN-specific. No PPO explanation implementation was added.

## Dashboard screenshots

Playwright or a comparable headless-browser runtime was not available during this repository cleanup. A human should capture the DQN dashboard screens for the three decisions above: the Q-head chart, the SHAP view, and the counterfactual view.
