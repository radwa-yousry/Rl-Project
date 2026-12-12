"""Generate real DQN decision explanations for all profile checkpoints."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.agents.dqn.agent import DoubleDQNAgent
from src.agents.dqn.policy import DQNPolicy
from src.environment import MainLearningEnv
from src.multiagent.pipeline import run_episode
from src.xai.counterfactual_explainer import CounterfactualExplainer
from src.xai.shap_explainer import ShapActionExplainer


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "results" / "m3" / "checkpoints"
QLOG_DIR = ROOT / "results" / "m3" / "q_logs"
OUTPUT_DIR = ROOT / "results" / "m6" / "case_studies"
SUMMARY_PATH = ROOT / "results" / "m6" / "deletion_summary.csv"

PROFILES = ("mixed", "careless", "fast", "forgetful", "slow")
TAG = "seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256"
EXPECTED = {
    "mixed": (51, 60),
    "careless": (55, 60),
    "fast": (50, 60),
    "forgetful": (48, 60),
    "slow": (48, 60),
}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary = []

    for profile in PROFILES:
        checkpoint_name = f"dqn_{profile}_{TAG}.pt"
        qlog_name = f"dqn_{profile}_{TAG}.npz"
        checkpoint_path = CHECKPOINT_DIR / checkpoint_name
        qlog_path = QLOG_DIR / qlog_name
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
        if not qlog_path.exists():
            raise FileNotFoundError(qlog_path)

        agent = DoubleDQNAgent.load(str(checkpoint_path), device="cpu")
        policy = DQNPolicy(agent)
        env = MainLearningEnv()
        env_profile = "average" if profile == "mixed" else profile

        with np.load(qlog_path) as data:
            if "obs" not in data.files:
                raise KeyError(f"{qlog_path} does not contain obs")
            background = data["obs"][:32].astype(np.float32).copy()

        shap = ShapActionExplainer(
            agent,
            env.feature_names,
            background,
            max_background=32,
        )
        counterfactual = CounterfactualExplainer(
            agent,
            env.feature_names,
            background,
        )

        result = run_episode(
            env,
            policy,
            env_profile,
            11,
            use_monitor=False,
            shap_explainer=shap,
            counterfactual_explainer=counterfactual,
            run_deletion_test=True,
        )

        payloads = [
            message["payload"]
            for message in result["blackboard_trace"]
            if message["kind"] == "explanation"
        ]
        if len(payloads) != 60:
            raise RuntimeError(
                f"{profile}: expected 60 decisions, got {len(payloads)}"
            )

        changed = sum(
            1
            for payload in payloads
            if payload.get("deletion_test")
            and payload["deletion_test"].get("action_changed")
        )
        decisions = len(payloads)
        change_rate = changed / decisions

        expected_changed, expected_decisions = EXPECTED[profile]
        if decisions != expected_decisions or changed != expected_changed:
            raise RuntimeError(
                f"{profile}: deletion aggregate differs: "
                f"{changed}/{decisions}; expected "
                f"{expected_changed}/{expected_decisions}"
            )

        output_path = OUTPUT_DIR / f"{profile}_seed11.json"
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "profile": profile,
                    "seed": 11,
                    "checkpoint": checkpoint_name,
                    "qlog": qlog_name,
                    "decisions": payloads,
                },
                file,
                indent=2,
            )

        summary.append({
            "profile": profile,
            "decisions": decisions,
            "changed": changed,
            "change_rate": change_rate,
        })
        shap.close()

    total_decisions = sum(row["decisions"] for row in summary)
    total_changed = sum(row["changed"] for row in summary)
    if total_changed != 252 or total_decisions != 300:
        raise RuntimeError(
            f"deletion total differs: {total_changed}/{total_decisions}; "
            "expected 252/300"
        )
    summary.append({
        "profile": "total",
        "decisions": total_decisions,
        "changed": total_changed,
        "change_rate": total_changed / total_decisions,
    })

    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["profile", "decisions", "changed", "change_rate"],
        )
        writer.writeheader()
        writer.writerows(summary)

    print(
        f"Deletion aggregate: {total_changed}/{total_decisions} "
        f"= {100 * total_changed / total_decisions:.2f}%"
    )


if __name__ == "__main__":
    main()
