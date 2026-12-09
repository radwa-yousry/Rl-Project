# Handoff to Member 5 - Progress Monitor forced revisions (Ablation B)

Status: **BLOCKED / PENDING.** The repository contains no Progress Monitor. Revision is only activity 3, chosen by the policy;
`info["alerts"]` and `interface.ProgressMessage` are passive and never alter the action. Nothing has been simulated or invented for this ablation.

Member 5 needs to provide:
1. A monitor with `override(obs, info, proposed_action) -> action` that may replace the agent's action by a Revision (activity 3) on a topic. It may use only observable
   quantities (estimated mastery, retention estimate, accuracy, alerts) - never `info["hidden"]`.
2. A switch to turn it on/off for the *same* trained agent (a policy wrapper or an env argument), default off so Members 1-4 results do not change.
3. A per-episode count of forced revisions (feeds the "revision frequency" metric already computed by `RecordingEnv`).

Then: set `PROGRESS_MONITOR_FACTORY` in `experiments/run_ablations.py`, evaluate the 5 final PPO checkpoints with the monitor on/off on the 200 test students, and compare
learning gain, reward, frustration, retention ratio, forgetting events. Because the trained agents never choose revision (frequency 0 in our runs), forced revisions are the only
source of revisions - a clear expected effect on retention only if forgetting events are non-trivial (we measured ~1.6 per episode).
