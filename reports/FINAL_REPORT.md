# Personalized Learning Path Recommendation — Final Consolidated Report

**Project idea:** #19 — Personalized Learning Path Recommendation Through Adaptive Decision-Making

## Team Information

> Fill in the full names and student IDs before submission.

| # | Full name | Student ID | GitHub | Main contribution |
|---|---|---|---|---|
| 1 | [Full name] | [Student ID] | Alaa-Alyy | M2 — Assessment review, baselines, evaluation framework, tabular sanity check |
| 2 | [Full name] | [Student ID] | Aya-114 | M1 — Environment, curriculum, ASSISTments calibration, reward and masks |
| 3 | [Full name] | [Student ID] | menna-elbanna | M3 — Masked Double DQN |
| 4 | [Full name] | [Student ID] | Radwa Yousry | M5 — Progress Monitor and multi-agent coordination |
| 5 | [Full name] | [Student ID] | Rawan | M4 — MaskablePPO, DQN-vs-PPO comparison and ablations |
| 6 | Sarah Mahmoud | [Student ID] | Sarahh Mahmoud | M6 — Explainability, dashboard and integration |

The per-member scope is listed in the README ("Phases and team plan": M1 environment, M2 evaluation, M3 Double DQN, M4 MaskablePPO, M5 multi-agent coordination, M6 XAI and integration).

## 1. Problem Statement & Motivation
Fixed lesson sequences treat every learner identically, wasting time on mastered topics and causing frustration on topics whose prerequisites are not yet met. This project models adaptive tutoring as a sequential decision-making problem using Reinforcement Learning (RL), Multi-Agent Systems (MAS), and Explainable AI (XAI) so that each student receives a personalized sequence of `(topic, activity)` recommendations.

## 2. Project Objectives & Expected Outcomes
- **Adaptive Curriculum Navigation:** Respect prerequisite dependencies across a 20-topic mathematics curriculum (`MainLearningEnv`, 80 discrete actions) and a 5-topic tabular sanity-check environment (`StudentEnv`, 243 states, 15 actions).
- **Measurable Success Criteria:** Maximize cumulative reward and normalized learning gain while keeping prerequisite violation rate at `0.0%` and minimizing student frustration.
- **Baselines & Reference:** Compare learned RL agents against four baselines (`FixedPathPolicy`, `RandomValidPolicy`, `GreedyWeakestPolicy`, `RuleBasedPolicy`) and an exact Dynamic Programming (`value_iteration`) reference in the tabular setting.

## 2.1 Role of RL, MAS and XAI
- **Why Reinforcement Learning.** Choosing the next activity is a sequential decision under uncertainty: each choice changes the student's hidden knowledge, its benefit appears only later (delayed reward), and the best choice depends on the student's profile. There is no labelled dataset of "correct next activities" for supervised learning, and fixed rules cannot adapt to every profile. RL learns a policy directly from interaction by maximising long-term learning gain while being penalised for frustration and wasted time.
- **Why a Multi-Agent System.** The tutor is split into agents with one responsibility each: Assessment (estimate mastery), Curriculum (allowed topics via the prerequisite mask), Recommendation (RL policy), Progress Monitor (detects stagnation or forgetting and can override the RL choice) and Explanation. They communicate through a shared Blackboard, which keeps components independent, testable and replaceable (DQN and PPO plug into the same slot), and lets a rule-based safety agent correct the learned policy.
- **Why Explainable AI.** Teachers and students must trust a recommendation before acting on it, and developers need to check that the agent uses sensible evidence. XAI (Q-head reward decomposition, SHAP and counterfactuals) shows which reward component and which student features drove each decision, and exposes weaknesses such as the agent's heavy reliance on `session_step` (Section 11).

## 3. Environment & MDP Formulation
- **Main Environment (`src/environment/gymnasium_env.py`):** 20 ASSISTments skills calibrated with Bayesian Knowledge Tracing (BKT) and Item Response Theory (IRT), 63-dimensional observation vector (estimated mastery, recency, response signals), and 80 actions (20 topics × 4 activities: Lesson, Easy Practice, Hard Practice, Revision).
- **Student Profiles (`src/environment/profiles.py`):** Four training/evaluation profiles (`fast`, `slow`, `forgetful`, `careless`), plus `average` as a neutral reference profile.
- **Tabular Environment (`src/environment/tabular_env.py`):** 5 topics × 3 mastery levels (243 states), 15 actions, with exact `(P, R)` transition/reward export via `get_model()`.
- **Episode:** at most 60 steps (`horizon=60`), discount `γ = 0.95`; the episode terminates early if true mastery reaches 0.85 on every topic.

### 3.1 Reward Function (`src/environment/reward.py`, `src/environment/config.py`)

The Recommendation Agent is trained on the decomposed reward

```
r_t = α·Δmastery + β·mastery_bonus − λ·time_cost − δ·challenge_violation − η·prereq_violation
α = 20,  β = 2,  λ = 0.15,  δ = 0.25,  η = 1   (selected on the validation population)
```

| Term | Definition |
|---|---|
| `Δmastery` | Change of the hidden-assessment score summed over all topics, so forgetting is negative and forget/relearn cycles earn nothing |
| `mastery_bonus` | 1 the first time in an episode a topic reaches 0.85 (paid once per topic to prevent bonus farming) |
| `time_cost` | Minutes spent on the activity / 10 |
| `challenge_violation` | 1 if the true success probability of the served item is outside the band [0.40, 0.85] |
| `prereq_violation` | 1 if the chosen topic has a prerequisite below the 0.60 estimated-mastery threshold (always 0 under the action mask) |

For the Double DQN the five terms are grouped into three Q-heads whose sum equals the total reward: `mastery_gain = α·Δmastery + β·bonus`, `challenge_fit = −δ·challenge − η·prereq`, `time_cost = −λ·time`.

**Two different mastery thresholds.** `0.85` is the per-topic "mastered" threshold used by the environment (bonus and termination). `0.8` is the evaluation target on *mean* true mastery used by `mastery_reach_rate` and `steps_to_mastery` in `src/evaluation/metrics.py` (`MASTERY_THRESHOLD = 0.8`). Both values are intentional.

## 4. Multi-Agent System Architecture (`src/multiagent/`)
The tutoring pipeline (`src/multiagent/pipeline.py`) coordinates specialized components over a shared `Blackboard`. Every step posts typed messages along the chain Student Environment → Assessment → Curriculum → Recommendation → Progress Monitor → Explanation → Student Environment, and the full trace is returned with each episode.
1. **Student Simulator (`MainLearningEnv`):** Simulates stochastic student responses, learning, and forgetting.
2. **Assessment Agent (environment-side, `KnowledgeTracer` in `src/environment/student_model.py`):** Updates per-topic mastery estimates from observed answers and detects knowledge gaps. It is part of the environment and publishes its estimate through the Blackboard; it does not learn.
3. **Curriculum Agent (environment-side, `Curriculum` in `src/environment/curriculum.py`):** Enforces prerequisite DAG constraints and provides the valid `action_mask`. Like the Assessment Agent, it is a deterministic environment component that posts to the Blackboard.
4. **Recommendation Agent (learning agent):** Selects the next `(topic, activity)` using Masked Double DQN or MaskablePPO.
5. **Progress Monitor Agent (`progress_monitor.py`, rule-based agent):** Detects stagnation (estimated gain < 0.01 for 10 consecutive steps) and forgetting (estimated mastery drop > 0.15) and overrides the recommendation with a valid Revision action, with a 10-step cooldown.
6. **Explanation Agent (`src/xai/explanation_agent.py`):** Synthesizes human-readable explanations for every executed decision.

### 4.1 Agent Specifications (state, action, reward / decision rule)

The two interacting decision-making agents are the **Recommendation Agent** (learned policy) and the **Progress Monitor** (rule-based supervisor). The Monitor can veto and replace the learned action, so the executed behaviour is the result of both agents.

| Agent | State / input | Action space | Reward or decision rule |
|---|---|---|---|
| Recommendation (Double DQN / MaskablePPO) | 63-dim observation: 20 estimated mastery + 20 recent accuracy + 20 retention + last activity, session step, frustration | 80 discrete `(topic, activity)` actions, `a = 4·topic + activity`, filtered by the prerequisite mask | Reward `r_t` of Section 3.1 (maximises the discounted return, γ = 0.95) |
| Progress Monitor | Estimated mastery vector, executed topic, reward and environment alerts | Keep the proposed action, or replace it with `Revision` on the weakest forgotten / weakest unlocked topic | Rule-based (no reward): fires on stagnation or forgetting, respects the mask and a 10-step cooldown |
| Assessment (KnowledgeTracer) | Student answers and activity history | Publishes mastery estimates and knowledge gaps | Bayesian knowledge tracing update (no reward) |
| Curriculum | Estimated mastery and the 20-topic prerequisite DAG | Publishes the 80-dim action mask and candidate topics | Prerequisite rule: topic unlocked when every prerequisite ≥ 0.60 (no reward) |
| Explanation | Executed action, Q-heads, SHAP, counterfactuals, Monitor alerts | Natural-language explanation | Template-based (no reward) |

**Interaction evidence.** `forced_revisions` in every episode result counts how often the Monitor overrode the RL agent; the Blackboard trace records the proposed and executed action for every step, and Section 11 analyses a Monitor-forced decision (episode 8, step 32).

## 5. Reinforcement Learning Algorithms & Comparison
- **RL Algorithm #1 — Masked Double DQN (`src/agents/dqn/`):** Decomposed multi-head Q-network with target network soft updates (`tau=0.005`), n-step returns (`n=3`), and action-masking so invalid prerequisites receive `-inf` Q-values.
- **RL Algorithm #2 — MaskablePPO (`src/agents/ppo/`):** On-policy actor-critic with clipped surrogate objective and invalid action masking (`sb3_contrib.MaskablePPO`).
- **Comparative Results (200 test students, 5 seeds, from [`comparison_report.md`](../results/m4/comparison/comparison_report.md)):**
  - **Double DQN (greedy):** Reward `24.20 ± 2.65`, Learning Gain `0.155 ± 0.011`, Prerequisite Violations `0.000`.
  - **MaskablePPO (deterministic):** Reward `21.23 ± 4.38`, Learning Gain `0.140 ± 0.017`, Prerequisite Violations `0.000`.
  - **MaskablePPO (stochastic):** Reward `27.53 ± 2.87`, Learning Gain `0.171 ± 0.015`, Prerequisite Violations `0.000`.
  - **Baselines:** Rule-Based (`26.65`), Random Valid (`21.32`), Greedy Weakest (`13.67`), Fixed Path (`3.39`).

## 6. Explainable AI (XAI) Methods (`src/xai/`)
1. **Q-Head Reward Decomposition (`q_head_explainer.py`):** Decomposes DQN Q-values into per-reward-head contributions.
2. **SHAP Feature Attribution (`shap_explainer.py`):** Computes feature-level SHAP values explaining why the chosen action was preferred.
3. **Counterfactual & Deletion Analysis (`counterfactual_explainer.py`):** Identifies minimal feature perturbations that change the recommended action and verifies feature importance via deletion tests.
4. **Natural-Language Explanation Agent (`explanation_agent.py`):** Translates state features, monitor overrides, and Q-values into clear tutor justifications.

## 7. Tabular Sanity Check (`src/environment/tabular_env.py`, `src/algorithms/`)
As a validation sanity check (not counted as one of the two Deep RL techniques), a 5-topic, 243-state, 15-action `StudentEnv` exports exact `(P, R)` transition and reward tensors via `get_model()` to verify that model-free tabular Q-learning (`tabular_q_learning.py`) converges toward the exact Dynamic Programming `value_iteration` reference (`dynamic_programming.py`).

## 8. Interactive GUI & Reproducibility
- **Web GUI (`gui/`):** Launch with `python -m gui` (`http://localhost:8000`) for an offline-capable FastAPI + SPA dashboard with 5 screens: Home, Live Tutor (20-topic SVG skill map, playback, monitor alerts), Why this choice? (Q-head decomposition, SHAP, Counterfactuals), Compare (side-by-side policies), and Results (saved 200-student benchmarks & figures).
- **Tests:** Run `python -m pytest tests -q` from the repository root (160 tests, including `tests/m4/test_ppo.py`).
- **DQN vs PPO comparison:** `python -m experiments.m4.compare_dqn_ppo` regenerates the comparison tables from the saved per-seed evaluations in `results/m4/comparison/cache/` and the PPO training logs in `results/m4/logs/`. The repository contains the final MaskablePPO checkpoints for seeds 0 and 1 (re-evaluating them reproduces the saved results exactly); the seed 2–4 checkpoints were not committed and must be added from the original training run, because retraining is not bit-identical across library versions.

## 9. Key Figures

| Figure | Caption |
| --- | --- |
| ![Learning curves by student profile](../results/m1/figures/fig_learning_curves.png) | Simulated learning trajectories across student profiles. |
| ![Mixed-profile DQN learning curve](../results/m3/plots/curves_mixed_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.png) | Mixed-profile Double DQN training curve. |
| ![Learning-gain comparison](../results/m4/comparison/learning_gain_comparison.png) | Normalized learning gain across evaluated policies. |
| ![Sample efficiency](../results/m4/comparison/sample_efficiency.png) | PPO evaluation quality by training budget. |
| ![Five-seed stability](../results/m4/comparison/five_seed_stability.png) | Reward variability across five independent training seeds. |
| ![Ablation comparison](../results/m4/ablations/ablation_comparison.png) | Effects of action masking and forgetting ablations. |

## 10. Results Analysis and Interpretation

### DQN versus PPO

On the shared 200-student test population, deterministic Double DQN achieved mean cumulative reward **24.20 ± 2.65**, compared with **21.23 ± 4.38** for deterministic MaskablePPO. The Welch test gives **p = 0.153** and their 95% confidence intervals overlap, so the results do not establish a statistically significant winner. PPO's stochastic policy scored **27.53 ± 2.87**, showing that the choice to sample or act greedily materially changes PPO performance. PPO was less stable across seeds (a wider reward interval than DQN) and its measured reward continued increasing through the evaluated budget up to **200,000 steps**.

### Why the rule-based baseline scores higher

The Rule-Based baseline scores **26.65**, above either deterministic RL mean, because it encodes expert rules tailored to this simulator while RL must infer useful choices from reward feedback alone. RL nevertheless exceeds Fixed Path (**3.39**) and Greedy (**13.67**), adapts to student profiles, and provides learned-value explanations rather than relying only on a fixed sequence or a hand-coded heuristic.

### Mastery metrics and evaluation horizon

Across the 200 TEST students, mean initial true mastery is **0.505 (50.51%)** over 20 topics, versus the **0.8** target. A 60-step horizon provides only about **3 activities per topic**; as a result, every agent has `mastery_reach_rate = 0` and `steps_to_mastery = 60`, so these metrics do not discriminate among agents in this evaluation. Evaluating with a longer horizon is future work.

### Ablations and prerequisite safety

The ablation results compare action masking and forgetting conditions; prerequisite violations remain **0%** in the reported conditions.

## 11. Explainable AI on Actual Agent Decisions

The following examples were produced from 600 decisions across 10 episodes using the saved mixed seed-zero DQN and the first 32 observations in its Q-log as the SHAP background.

### Monitor-forced revision — episode 8, step 32

![SHAP attributions for the monitor-forced revision](../results/m6/fig_shap_example_2.png)

The Progress Monitor replaced the recommendation with action **47**, Revision on Multiplication Fractions. The executed action's Q-head contributions were mastery gain **+2.852365**, challenge fit **−0.150999**, and time cost **−0.195601**. The highest SHAP contributions were retention on Ordering Fractions (**+0.332594**), recent accuracy on Ordering Fractions (**+0.328304**), and estimated mastery on Addition and Subtraction Integers (**+0.275320**). The feature counterfactual says changing recent accuracy on Addition Whole Numbers from **0.545** to **0.500** changes the DQN's greedy action to **23**. Replacing five top SHAP features with background means changed the DQN greedy action from **58** to **37**; the corresponding Q-value changed from **2.566376** to **1.883549**. These counterfactual/deletion values describe the model's masked greedy recommendation, distinct from the monitor-forced executed action 47.

### First decision — episode 1, step 1

![SHAP attributions for the first decision](../results/m6/fig_shap_example_1.png)

The DQN executed action **2**, Hard practice on Addition Whole Numbers. The Q-head contributions were mastery gain **+1.747295**, challenge fit **−0.174853**, and time cost **−0.216101**. `session_step` was the largest SHAP feature (**0.000000** observed value, **+0.553535** SHAP); recent accuracy on Addition and Subtraction Integers contributed **−0.225619**. The counterfactual reports that changing `session_step` from **0.000** to **0.129** changes the greedy action to **0**. Ablating five features did not change the greedy action; its Q-value changed from **1.356342** to **1.547409**.

Across all decisions, a single-feature counterfactual was found in **600/600 (100.0%)** of the tested DQN decision states. Five-feature deletion changed the masked greedy action in **523/600 (87.2%)**. These percentages summarize how often the implemented search found an alternative and how often the specified perturbation changed the greedy recommendation; they are not measures of predictive accuracy or causal fidelity. The complete decision-level data and additional contrast are in [`xai_examples.md`](../results/m6/xai_examples.md), with structured data in [`xai_examples.json`](../results/m6/xai_examples.json).

**Limitations.** The Q-head, SHAP, and counterfactual/deletion explainers require DQN Q-values, so they explain DQN decisions only. PPO decisions are explained through Progress Monitor alerts and the Explanation Agent, not these Q-value methods. Counterfactual and deletion results are model behavior under feature perturbations, not causal effects; for monitor-forced actions, their action comparison is against the DQN's masked greedy recommendation rather than the forced action.

## 12. Supplementary Tabular Prototype (`src/idea19/`)

`src/idea19/` is a small, self-contained tabular version of the same problem and is **not** part of the main pipeline or of the DQN/PPO results above. It models 4 programming topics (Variables, Loops, Functions, Recursion) × 3 mastery levels (81 states) and 12 actions (topic × difficulty), and implements:

- Dynamic Programming references (policy evaluation, policy iteration, value iteration) — `dp.py`
- On-policy and off-policy Monte Carlo control — `mc.py`, `offpolicy.py`
- A cooperative two-agent Monte Carlo tutor (a Topic Agent and a Difficulty Agent) — `multiagent.py`
- Tabular explanations (counterfactual, rule-based, Q-margin and visit-count) — `xai.py`

It is shown in the "Idea 19" tab of the Streamlit dashboard (`app/streamlit_app.py`) and tested in `tests/test_idea19.py`. It was used as an exact, inspectable prototype; all reported results come from the 20-topic `MainLearningEnv`.

## 13. Implementation Progress and Remaining Work

**Completed**

- 20-topic calibrated student environment with action masks, decomposed reward and a 5-topic exact tabular environment.
- Multi-agent pipeline with Blackboard communication and a Progress Monitor that overrides the learned policy.
- Two RL techniques (Masked Double DQN and MaskablePPO), each trained with 5 seeds and compared on the same 200 test students against four baselines.
- Evaluation: cumulative reward, normalised learning gain, prerequisite violation rate, frustration rate, sample efficiency, seed stability, masking/forgetting ablations and robustness to simulator mis-calibration.
- XAI: Q-head reward decomposition, SHAP, counterfactual and deletion analysis, and natural-language explanations, applied to 600 real DQN decisions.
- FastAPI web GUI and Streamlit dashboard; 160 automated tests.

**Remaining work / limitations**

- Neither RL agent beats the hand-written Rule-Based baseline (26.65) when acting greedily; PPO's evaluation reward was still increasing at 200,000 steps, so longer training is the first next step.
- Extend the evaluation horizon beyond 60 steps so that `mastery_reach_rate` and `steps_to_mastery` can discriminate between agents.
- Save intermediate DQN checkpoints so DQN sample efficiency can be compared budget-by-budget with PPO.
- Extend feature-level XAI (SHAP/counterfactuals) to PPO, e.g. on the policy logits.
- Validate the simulator and the learned policies with real student data.
