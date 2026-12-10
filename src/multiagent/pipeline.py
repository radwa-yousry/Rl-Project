"""Connect the environment, assessment, curriculum, policy, monitor, and explanation stages."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

from src.multiagent.blackboard import Blackboard
from src.multiagent.config import DEFAULT_MULTIAGENT_CONFIG, MultiAgentConfig
from src.multiagent.progress_monitor import ProgressMonitor


def _read_q_values(policy: Any, observation: np.ndarray, mask: np.ndarray) -> Any:
    """Return policy Q-values when the selected policy exposes them."""
    q_method = getattr(policy, "q_values", None)
    if callable(q_method):
        return q_method(observation, mask)
    agent = getattr(policy, "agent", None)
    q_method = getattr(agent, "q_values", None)
    if callable(q_method):
        return q_method(observation, mask)
    return None


def _json_values(values: Any) -> Any:
    """Convert optional array-like Q-values to finite JSON-safe values."""
    if values is None:
        return None
    array = np.asarray(values)
    if array.ndim == 0:
        value = float(array)
        return value if np.isfinite(value) else None
    return [float(value) if np.isfinite(value) else None for value in array.reshape(-1)]


def _placeholder_explanation(action_description: str, alerts: Sequence[str]) -> str:
    """Return placeholder text until Member 6 plugs in the Explanation Agent."""
    suffix = f" Active alerts: {', '.join(alerts)}." if alerts else ""
    return f"Placeholder explanation for {action_description}.{suffix}"


def run_episode(
    env: Any,
    policy: Any,
    profile: Optional[str],
    seed: int,
    use_monitor: bool = True,
    explanation_agent: Optional[Callable[[str, Sequence[str]], str]] = None,
    monitor_config: MultiAgentConfig = DEFAULT_MULTIAGENT_CONFIG,
) -> Dict[str, Any]:
    """Run one student episode and return metrics plus the shared blackboard trace."""
    obs, info = env.reset(seed=seed, options={"profile": profile})
    policy_reset = getattr(policy, "reset", None)
    if callable(policy_reset):
        policy_reset()

    blackboard = Blackboard()
    monitor = ProgressMonitor(config=monitor_config, enable_forced_revision=use_monitor)
    monitor.reset(info["estimated_mastery"])
    initial_mastery = np.asarray(env.initial_true_mastery, dtype=float).copy()
    initial_mean = float(initial_mastery.mean())
    steps_to_80 = 0 if initial_mean >= 0.8 else int(env.horizon)
    total_reward = 0.0
    violations = 0
    frustrations = 0
    forced_revisions = 0
    steps = 0
    final_mastery = initial_mastery.copy()
    done = False

    while not done:
        blackboard.begin_step()
        step_number = steps + 1
        blackboard.post(
            "student_environment",
            "assessment_agent",
            "answer",
            {
                "step": step_number,
                "correct": info.get("correct"),
                "topic": info.get("topic"),
                "activity": info.get("activity"),
                "initial_state": steps == 0,
            },
        )

        snapshot = env.blackboard(info, total_reward)
        estimated_mastery = np.asarray(info["estimated_mastery"], dtype=float)
        blackboard.post(
            "assessment_agent",
            "curriculum_agent",
            "knowledge_state",
            {
                "step": step_number,
                "estimated_mastery": estimated_mastery.tolist(),
                "recent_accuracy": np.asarray(info["recent_accuracy"]).tolist(),
                "attempts": np.asarray(info["attempts"]).tolist(),
                "knowledge_gaps": snapshot.assessment.knowledge_gaps,
            },
        )

        mask = np.asarray(info["action_mask"], dtype=bool)
        blackboard.post(
            "curriculum_agent",
            "recommendation_agent",
            "action_mask",
            {
                "step": step_number,
                "mask": mask.tolist(),
                "candidate_topics": snapshot.curriculum.candidate_topics,
            },
        )

        proposed_action = int(policy.predict(obs, mask))
        if not 0 <= proposed_action < mask.size or not mask[proposed_action]:
            raise ValueError(f"policy selected masked or out-of-range action {proposed_action}")
        q_values = _read_q_values(policy, obs, mask)
        q_heads_method = getattr(policy, "q_head_values", None)
        if not callable(q_heads_method):
            q_heads_method = getattr(getattr(policy, "agent", None), "q_head_values", None)
        q_heads = q_heads_method(obs) if callable(q_heads_method) else None
        blackboard.post(
            "recommendation_agent",
            "progress_monitor",
            "action_and_q_values",
            {
                "step": step_number,
                "recommended_action": proposed_action,
                "q_values": _json_values(q_values),
                "q_heads": {key: _json_values(value) for key, value in q_heads.items()}
                if q_heads is not None
                else None,
                "action_mask": mask.tolist(),
            },
        )

        action, was_forced = monitor.override_action(proposed_action, obs, mask, env)
        if not 0 <= action < mask.size or not mask[action]:
            raise ValueError(f"progress monitor selected masked or out-of-range action {action}")
        if was_forced:
            monitor.mark_forced_revision()
        next_obs, reward, terminated, truncated, next_info = env.step(action)
        steps += 1
        total_reward += float(reward)
        violations += int(next_info["prereq_violation"])
        frustrations += int(next_info["frustrated"])
        forced_revisions += int(was_forced)

        final_mastery = np.asarray(next_info["hidden"]["true_mastery"], dtype=float).copy()
        if steps_to_80 == int(env.horizon) and float(final_mastery.mean()) >= 0.8:
            steps_to_80 = steps
        monitor_info = {
            key: next_info[key]
            for key in ("alerts", "topic", "action_id", "reward_components", "weighted_components")
            if key in next_info
        }
        progress = monitor.update(reward, monitor_info, next_info["estimated_mastery"])
        blackboard.post(
            "progress_monitor",
            "explanation_agent",
            "reward_and_alerts",
            {
                "step": step_number,
                **progress,
                "recommended_action": proposed_action,
                "executed_action": action,
                "forced_revision": was_forced,
                "decision_mask": mask.tolist(),
            },
        )

        description = next_info["action_description"]
        explain = explanation_agent or _placeholder_explanation
        explanation = explain(description, progress["alerts"])
        blackboard.post(
            "explanation_agent",
            "student_environment",
            "explanation",
            {"step": step_number, "text": explanation, "action_description": description},
        )

        obs, info = next_obs, next_info
        done = bool(terminated or truncated)

    denom = max(1e-6, 1.0 - initial_mean)
    return {
        "total_reward": float(total_reward),
        "cumulative_reward": float(total_reward),
        "steps_to_80_mastery": int(steps_to_80),
        "final_mastery": final_mastery.tolist(),
        "final_mastery_mean": float(final_mastery.mean()),
        "learning_gain": float((final_mastery.mean() - initial_mean) / denom),
        "prereq_violation_rate": violations / max(steps, 1),
        "frustration_rate": frustrations / max(steps, 1),
        "forced_revisions": forced_revisions,
        "steps": steps,
        "blackboard_trace": blackboard.trace.copy(),
    }
