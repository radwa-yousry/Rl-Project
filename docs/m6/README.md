# Member 6: Explainable AI and Dashboard

The XAI implementation is under `src/xai/`:

- `q_head_explainer.py` for DQN reward-head decomposition
- `shap_explainer.py` for SHAP DeepExplainer on observable features
- `counterfactual_explainer.py` for masked constrained counterfactuals and deletion tests
- `explanation_agent.py` for natural-language explanations

The Streamlit dashboard is `app/streamlit_app.py`.

```powershell
python -m streamlit run app/streamlit_app.py
python -m pytest tests/m6 -q
python -m experiments.xai_case_studies
```

Dashboard or survey assets can be found in `docs/m6/`. Student clarity survey (15–20 participants): Not conducted (out of scope / future work).
