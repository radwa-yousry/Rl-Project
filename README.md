# Adaptive Learning Path Recommendation

![Adaptive Learning Path. Estimate mastery, choose an activity, and measure learning.](docs/media/learning-path.svg)

[Run locally](#run-everything) · [Environments](#environments-and-architecture) · [Validation](#validation-and-results) · [Team plan](#phases-and-team-plan)

## How it works

A fixed sequence gives every student the same lesson. This tutor uses evidence from answers, prerequisites, and forgetting to decide what each student should study next.

| What the tutor tracks | What the tutor decides |
| --- | --- |
| **Mastery.** Estimate knowledge across the curriculum as responses come in. | **Next activity.** Choose a lesson, easy practice, hard practice, or revision. |
| **Retention.** Simulate forgetting and track how recently skills were practised. | **Valid topics.** Keep recommendations within the set unlocked by prerequisites. |

**Implemented:** the simulated student, curriculum, reward, validation tools, masked Double DQN, MaskablePPO, multi-agent coordination, progress monitoring, XAI explanations, and the Streamlit dashboard.

## Environments and architecture

```mermaid
flowchart LR
    SIM["Student environment<br/>BKT / IRT simulator"] -->|"answer"| KT["Assessment<br/>KnowledgeTracer"]
    KT -->|"knowledge state"| CUR["Curriculum<br/>prerequisite mask"]
    CUR -->|"valid actions"| REC["Recommendation<br/>Double DQN / MaskablePPO"]
    REC -->|"action and Q-values"| MON["Progress monitor"]
    MON -->|"reward and alerts"| XAI["Explanation"]
    MON -->|"valid Revision override"| REC
    XAI -->|"natural-language explanation"| DASH["Streamlit dashboard"]
    SIM -->|"reward and observable state"| MON

    classDef environment fill:#eee5fa,stroke:#79529e,color:#322040;
    classDef planning fill:#f9ddea,stroke:#b53a68,color:#40192a;
    classDef feedback fill:#ebe7fa,stroke:#7161a8,color:#30234f;
    class SIM,KT,CUR environment;
    class REC planning;
    class MON,XAI,DASH feedback;
```

| Environment | State or observation | Actions | Role |
| --- | --- | --- | --- |
| `MainLearningEnv` | 63 observation features across 20 topics | 80 topic--activity pairs | POMDP for masked Double DQN and MaskablePPO |
| `StudentEnv` | 243 tabular states across 5 topics | 15 topic--difficulty pairs | Tabular Q-learning and dynamic-programming sanity check |

## Run everything

Install the repository dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the test suite:

```powershell
python -m pytest tests -q
```

Member 1 environment and validation:

```powershell
python -m demo.m1_usage_example
python -m demo.m1_team_integration_example
python -m pytest tests/m1 -q
```

Member 2 baselines and evaluation:

```powershell
python -m pytest tests/m2 -q
```

Member 3 Double DQN:

```powershell
python -m experiments.train_dqn --help
```

Member 4 MaskablePPO:

```powershell
python -m experiments.train_ppo --help
python -m experiments.compare_dqn_ppo
python -m experiments.run_ablations --monitor-only --episodes 200
python -m experiments.robustness_study --help
python -m experiments.tune_ppo --help
```

Member 5 population and monitor evaluation:

```powershell
python -m src.multiagent.population.run_population
python -m src.multiagent.population.run_population --students 20 --test-seeds 0 1 2 3 4
python -m src.multiagent.population.run_population --without-monitor
```

Member 6 dashboard:

```powershell
python -m streamlit run app/streamlit_app.py
```

## Results at a glance

- [M1 environment report](reports/Environment_Report_M1.docx)
- [M1 MDP specification](reports/MDP_Specification_M1.pdf)
- [M2 baselines and evaluation report](reports/Baselines_Evaluation_Report_M2.docx)
- [M3 Double DQN summary](results/m3/summary_seeds.md)
- [M4 PPO methodology](docs/m4/PPO_METHODOLOGY.md)
- [M4 DQN/PPO comparison](docs/m4/COMPARISON_REPORT.md)
- [M4 ablations](docs/m4/ABLATION_REPORT.md)
- [M4 robustness](docs/m4/ROBUSTNESS_REPORT.md)
- [M5 population results](docs/m5/population_results.md)
- [M5 monitor effect](docs/m5/monitor_effect.md)
- [M6 XAI case studies](docs/m6/XAI_CASE_STUDIES.md)
- [Results analysis](docs/RESULTS_ANALYSIS.md)

## Repository map

| Path | Contents |
| --- | --- |
| `src/environment/` | Student simulator, curriculum, reward, Gymnasium environment |
| `src/agents/dqn/` | Double DQN implementation |
| `src/agents/ppo/` | MaskablePPO implementation |
| `src/multiagent/` | Blackboard, progress monitor, pipeline, population evaluation |
| `src/xai/` | Q-head, SHAP, counterfactual, and deletion explanations |
| `experiments/` | Member 3--5 experiment scripts |
| `tests/` | Repository test suites |
| `results/m1/` ... `results/m6/` | Member result artifacts |
| `docs/m1/` ... `docs/m6/` | Member documentation |
| `app/streamlit_app.py` | Interactive XAI dashboard |

## Phases and team plan

| Phase | Scope |
| --- | --- |
| **Phase 1 - Design** | Define the learning problem, simulator, RL formulation, agent roles, and evaluation criteria. |
| **Phase 2 - Prototype** | Integrate a functional prototype and assemble implementation evidence. |
| **Phase 3 - Final system** | Complete comparative experiments, XAI analysis, and the final system. |

| Member | Contribution |
| --- | --- |
| M1 Aya | Environment, curriculum, ASSISTments calibration, reward, and masks |
| M2 Alaa | Assessment, baselines, evaluation, and tabular sanity check |
| M3 Menna | Masked Double DQN and decomposed Q-value evidence |
| M4 Rawan | MaskablePPO, comparison, and ablations |
| M5 Radwa | Progress monitoring and multi-agent coordination |
| M6 Sarah | Explainability, dashboard, and case studies |
