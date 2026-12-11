"""Run reproducible SHAP top-feature deletion evaluation for Member 6."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.agents.dqn.agent import DoubleDQNAgent
from src.environment.gymnasium_env import MainLearningEnv
from src.multiagent.pipeline import run_episode
from src.xai.counterfactual_explainer import CounterfactualExplainer
from src.xai.shap_explainer import ShapActionExplainer


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_DIR = ROOT / "results" / "m3" / "checkpoints"
QLOG_DIR = ROOT / "results" / "m3" / "q_logs"

CHECKPOINT_TEMPLATE = (
    "dqn_{profile}_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.pt"
)


def paths_for(profile: str) -> tuple[Path, Path]:
    filename = CHECKPOINT_TEMPLATE.format(profile=profile)
    return (
        CHECKPOINT_DIR / filename,
        QLOG_DIR / filename.replace(".pt", ".npz"),
    )


def evaluate_profile(profile_name: str, seed: int) -> tuple[list[dict], dict]:
    checkpoint, qlog = paths_for(profile_name)

    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    if not qlog.exists():
        raise FileNotFoundError(f"Missing Q-log: {qlog}")

    print(f"\n===== EVALUATING {profile_name.upper()} =====")
    print(f"Checkpoint: {checkpoint.name}")

    with np.load(qlog) as data:
        observations = data["obs"].astype(np.float32)
        masks = data["mask"].astype(bool)

    if observations.ndim != 2 or masks.ndim != 2:
        raise ValueError(f"Invalid Q-log dimensions for {profile_name}")
    if observations.shape[0] != masks.shape[0]:
        raise ValueError(f"Observation/mask row mismatch for {profile_name}")
    if observations.shape[1] != 63 or masks.shape[1] != 80:
        raise ValueError(
            f"Unexpected Q-log shape for {profile_name}: "
            f"obs={observations.shape}, masks={masks.shape}"
        )

    env = MainLearningEnv()
    shap_explainer = None

    try:
        feature_names = env.feature_names
        if len(feature_names) != observations.shape[1]:
            raise ValueError("Feature names do not match Q-log observations")

        agent = DoubleDQNAgent.load(
            str(checkpoint),
            env=env,
            device="cpu",
        )

        background = observations[:32]

        shap_explainer = ShapActionExplainer(
            agent=agent,
            feature_names=feature_names,
            background_observations=background,
            max_background=32,
        )

        counterfactual_explainer = CounterfactualExplainer(
            agent=agent,
            feature_names=feature_names,
            background_observations=background,
        )

        # "mixed" represents the environment's default mixed profile.
        episode_profile = None if profile_name == "mixed" else profile_name

        episode = run_episode(
            env=env,
            policy=agent,
            profile=episode_profile,
            seed=seed,
            use_monitor=False,
            shap_explainer=shap_explainer,
            counterfactual_explainer=counterfactual_explainer,
            run_deletion_test=True,
        )

        trace = episode.get("blackboard_trace", [])
        rows = []

        for message in trace:
            if message.get("kind") != "explanation":
                continue

            payload = message.get("payload", {})
            deletion = payload.get("deletion_test")

            if not isinstance(deletion, dict):
                continue

            rows.append({
                "profile": profile_name,
                "seed": seed,
                "step": payload.get("step"),
                "original_action": deletion.get("original_action"),
                "ablated_action": deletion.get("ablated_action"),
                "action_changed": bool(deletion.get("action_changed")),
                "features_ablated": deletion.get("features_ablated"),
                "original_q_value": deletion.get("original_q_value"),
                "ablated_q_value": deletion.get("ablated_q_value"),
                "ablated_feature_names": "; ".join(
                    item.get("feature", "")
                    for item in deletion.get("ablated_features", [])
                ),
                "final_mastery_mean": episode.get("final_mastery_mean"),
                "learning_gain": episode.get("learning_gain"),
                "total_reward": episode.get("total_reward"),
            })

        if not rows:
            raise RuntimeError(
                f"No deletion results were collected for {profile_name}. "
                "Check that SHAP explanations and deletion_test are enabled."
            )

        changed = sum(row["action_changed"] for row in rows)
        total = len(rows)

        summary = {
            "profile": profile_name,
            "seed": seed,
            "decisions": total,
            "changed": changed,
            "unchanged": total - changed,
            "change_rate": changed / total,
            "final_mastery_mean": episode.get("final_mastery_mean"),
            "learning_gain": episode.get("learning_gain"),
            "total_reward": episode.get("total_reward"),
            "steps": episode.get("steps"),
        }

        print(
            f"Deletion results: {changed}/{total} changed "
            f"({summary['change_rate']:.2%})"
        )
        print(f"Final mastery: {summary['final_mastery_mean']:.4f}")
        print(f"Learning gain: {summary['learning_gain']:.4f}")
        print(f"Total reward: {summary['total_reward']:.4f}")

        return rows, summary

    finally:
        if shap_explainer is not None:
            shap_explainer.close()

        close = getattr(env, "close", None)
        if callable(close):
            close()


def write_csv(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("Cannot write an empty evaluation CSV")

    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(summaries: list[dict], output_path: Path) -> None:
    total_decisions = sum(item["decisions"] for item in summaries)
    total_changed = sum(item["changed"] for item in summaries)
    total_unchanged = total_decisions - total_changed
    overall_rate = total_changed / total_decisions if total_decisions else 0.0

    lines = [
        "# Member 6 - SHAP Feature Deletion Evaluation",
        "",
        "## Evaluation configuration",
        "",
        "- Policy: trained Double DQN",
        "- Explanation: SHAP action explanation",
        "- Ablation: replace the five highest-ranked SHAP features "
        "with their background mean values",
        "- Action mask: held fixed during ablation",
        "- Monitor: disabled (`use_monitor=False`)",
        f"- Episode seed: {summaries[0]['seed']}",
        "",
        "## Results by profile",
        "",
        "| Profile | Decisions | Changed | Unchanged | Change rate |",
        "|---|---:|---:|---:|---:|",
    ]

    for item in summaries:
        lines.append(
            f"| {item['profile']} | {item['decisions']} | "
            f"{item['changed']} | {item['unchanged']} | "
            f"{item['change_rate']:.2%} |"
        )

    lines.extend([
        "",
        "## Overall results",
        "",
        f"- Total decisions: **{total_decisions}**",
        f"- Changed actions: **{total_changed}**",
        f"- Unchanged actions: **{total_unchanged}**",
        f"- Overall action change rate: **{overall_rate:.2%}**",
        "",
        "## Interpretation and limitations",
        "",
        "The action change rate measures how sensitive the DQN policy's "
        "selected actions are to replacing the highest-ranked SHAP features "
        "with their background mean values under the tested conditions.",
        "",
        "This is perturbation-based sensitivity analysis, not causal evidence. "
        "Mean replacement can create unrealistic feature combinations, and "
        "correlated features may affect the measured importance. Each profile "
        "is evaluated with one episode seed in this run; multi-seed evaluation "
        "is needed to assess robustness.",
        "",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Member 6 SHAP feature deletion across DQN profiles."
    )
    parser.add_argument(
        "--profiles",
        default="mixed,careless,fast,forgetful,slow",
        help="Comma-separated checkpoint profiles.",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "m6"),
    )
    args = parser.parse_args()

    profiles = [item.strip().lower() for item in args.profiles.split(",")]
    profiles = [item for item in profiles if item]

    if not profiles:
        parser.error("At least one profile is required")

    output_dir = Path(args.output_dir)
    all_rows = []
    summaries = []

    for profile in profiles:
        rows, summary = evaluate_profile(profile, args.seed)
        all_rows.extend(rows)
        summaries.append(summary)

    csv_path = output_dir / "deletion_evaluation.csv"
    report_path = output_dir / "deletion_evaluation_report.md"

    write_csv(all_rows, csv_path)
    write_report(summaries, report_path)

    print("\n===== EVALUATION OUTPUTS =====")
    print(f"CSV report: {csv_path}")
    print(f"Markdown report: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
