"""Member 4 ablation studies (reduced budget, same seeds/students for comparable conditions).

    python -m experiments.run_ablations --steps 50000 --seeds 0 1 2 --time-budget 240   # resumable, re-run until complete

A  without action masking   MaskablePPO(mask) vs PPO that sees all 80 actions (env unchanged, invalid picks penalised)
B  without Progress-Monitor forced revisions   -> BLOCKED/PENDING (no such mechanism exists in the repo, see handoff below)
C  without forgetting       MainLearningEnv(forgetting=False) vs normal (trained and cross-evaluated)

Masked/normal reference runs reuse the default-config checkpoint saved at the same budget by experiments.train_ppo
(``ppo_mixed_seed{s}_..._step50000.zip``), so no run is duplicated.  Outputs -> results/m4/ablations/.
"""
import argparse
import json
import os

import numpy as np

from experiments.m4_common import (Clock, EXTRA, METRICS, across_seeds, cfg_tag, evaluate_extended, fit_ppo, flat, mpl,
                                   run_tag, t_ci95, write_csv, write_json, metadata)
from src.agents.ppo.agent import PPOConfig, load_model
from src.agents.ppo.policy import PPOPolicy

OUT = "results/m4/ablations"
MAIN = "results/m4"
SHOW = ["cumulative_reward", "learning_gain", "prereq_violation_rate", "frustration_rate", "mastery_reach_rate",
        "steps_to_mastery", "retention_ratio", "forgetting_events", "revision_frequency", "final_mastery"]

HANDOFF = """Experiment B is BLOCKED/PENDING: the repository contains no Progress Monitor and no forced-revision mechanism.
Revision exists only as ordinary activity 3 chosen by the policy; `info["alerts"]` (stagnation / forgetting-risk / frustration)
and `interface.ProgressMessage` are passive reporting structures that never change the action.
Member 5 must provide (see docs/m4/PROGRESS_MONITOR_HANDOFF.md):
  1. a monitor object with  override(obs, info, proposed_action) -> action  that may REPLACE the agent's action with a Revision
     (activity 3) on a topic, using only observable quantities (estimated mastery, retention estimate, alerts) - never info["hidden"];
  2. an on/off switch (e.g. MainLearningEnv(progress_monitor=...) or a policy wrapper) so the identical agent can be evaluated with
     forced revisions enabled and disabled;
  3. a log of how many revisions were forced per episode (for the 'revision frequency' metric).
Once this exists, add its factory to `PROGRESS_MONITOR_FACTORY` below and re-run: the evaluation code path is ready."""
PROGRESS_MONITOR_FACTORY = None     # <- Member 5 plugs in here


def mean_ci(rows, m):
    v = [r[m] for r in rows]
    return float(np.mean(v)), t_ci95(v)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--time-budget", type=float, default=None)
    a = p.parse_args(argv)
    clock = Clock(a.time_budget)
    base_cfg = PPOConfig()
    cfg = PPOConfig(steps=a.steps)
    nomask_cfg = PPOConfig(steps=a.steps, use_masking=False)
    N, seeds = a.episodes, a.seeds
    budget_key = {50_000: "step50000"}.get(a.steps)
    # ---- training (resumable)
    ckpts = {}
    for s in seeds:
        ref = f"{MAIN}/checkpoints/ppo_{run_tag('mixed', s, base_cfg)}_{budget_key}.zip" if budget_key else None
        if ref and os.path.exists(ref):
            ckpts[("masked", s)] = ref
        else:
            st = fit_ppo("abl_masked", s, cfg, OUT, {}, clock)
            if st["done"]:
                ckpts[("masked", s)] = f"{OUT}/checkpoints/ppo_{st['tag']}_final.zip"
        st = fit_ppo("abl_nomask", s, nomask_cfg, OUT, {}, clock)
        if st["done"]:
            ckpts[("nomask", s)] = f"{OUT}/checkpoints/ppo_{st['tag']}_final.zip"
        st = fit_ppo("abl_nofgt", s, cfg, OUT, {"forgetting": False}, clock)
        if st["done"]:
            ckpts[("nofgt", s)] = f"{OUT}/checkpoints/ppo_{st['tag']}_final.zip"
    # ---- evaluation matrix: (condition name, checkpoint family, env_kwargs, use_mask)
    conds = [("A1 masked | forgetting on", "masked", {}, True),
             ("A2 NO MASK | forgetting on", "nomask", {}, False),
             ("C1 forgetting on (trained on, tested on)", "masked", {}, True),
             ("C2 forgetting OFF (trained off, tested off)", "nofgt", {"forgetting": False}, True),
             ("C3 trained ON, tested OFF", "masked", {"forgetting": False}, True),
             ("C4 trained OFF, tested ON", "nofgt", {}, True)]
    per = {}
    for name, fam, kw, um in conds:
        for s in seeds:
            if (fam, s) not in ckpts:
                continue
            key = "".join(c for c in json.dumps(kw, sort_keys=True) if c.isalnum() or c in "_-") or "default"
            cp = f"{OUT}/cache/{fam}_{s}_{key}_{N}_{a.steps}.json"
            if os.path.exists(cp):
                per[(name, s)] = json.load(open(cp))
                continue
            if clock.expired(25):
                continue
            model = load_model(ckpts[(fam, s)])
            summ, _ = evaluate_extended(lambda: PPOPolicy(model, use_mask=um), N, "test", kw)
            per[(name, s)] = flat(summ)
            os.makedirs(os.path.dirname(cp), exist_ok=True)
            json.dump(per[(name, s)], open(cp, "w"))
    need = sum(1 for _, fam, _, _ in conds for s in seeds)
    if len(per) < need or len(ckpts) < 3 * len(seeds):
        print(f"PARTIAL: {len(ckpts)}/{3 * len(seeds)} checkpoints, {len(per)}/{need} evaluations - re-run to continue")
        return 2
    # ---- summary
    rows, js = [], {}
    for name, *_ in conds:
        runs = [per[(name, s)] for s in seeds]
        js[name] = {m: {"mean": mean_ci(runs, m)[0], "ci95": mean_ci(runs, m)[1]} for m in SHOW}
        rows.append({"condition": name, "n_seeds": len(seeds),
                     **{f"{m}_{k}": js[name][m][k] for m in SHOW for k in ("mean", "ci95")}})
    rows.append({"condition": "B  without Progress-Monitor forced revisions", "n_seeds": 0,
                 "cumulative_reward_mean": "BLOCKED/PENDING"})
    write_csv(f"{OUT}/ablation_summary.csv", rows)
    write_json(f"{OUT}/ablation_summary.json", {"results": js, "B": {"status": "BLOCKED/PENDING", "handoff": HANDOFF},
               "steps": a.steps, "seeds": seeds, "test_episodes": N,
               "configs": {"standard": cfg.as_dict(), "no_mask": nomask_cfg.as_dict()}, "meta": metadata()})
    # paired differences (same seed index / same students)
    def diff(c1, c2, m):
        d = [per[(c2, s)][m] - per[(c1, s)][m] for s in seeds]
        return float(np.mean(d)), t_ci95(d)
    L = ["# Ablation results (auto-generated; reduced budget)\n",
         f"{a.steps:,}-step PPO runs, seeds {seeds}, {N} TEST students (seed base 30000); mean ± 95% t-interval over seeds. "
         "Same students for every condition. Small budget and 3 seeds: treat as a pilot.\n",
         "| Condition | reward | gain | violation | frustration | reach | retention | forget events | revision freq |", "|---|---|---|---|---|---|---|---|---|"]
    for name, *_ in conds:
        r = js[name]
        L.append(f"| {name} | " + " | ".join(f"{r[m]['mean']:.3f} ± {r[m]['ci95']:.3f}" for m in
                 ["cumulative_reward", "learning_gain", "prereq_violation_rate", "frustration_rate", "mastery_reach_rate",
                  "retention_ratio", "forgetting_events", "revision_frequency"]) + " |")
    L += ["| B without forced revisions | BLOCKED/PENDING | | | | | | | |", ""]
    for title, c1, c2 in (("A: removing the mask (A2 - A1)", "A1 masked | forgetting on", "A2 NO MASK | forgetting on"),
                          ("C: removing forgetting, retrained agent (C2 - C1)", "C1 forgetting on (trained on, tested on)", "C2 forgetting OFF (trained off, tested off)")):
        L.append(f"**{title}** (paired by seed): " + "; ".join(
            f"{m} {diff(c1, c2, m)[0]:+.3f} ± {diff(c1, c2, m)[1]:.3f}" for m in
            ("cumulative_reward", "learning_gain", "prereq_violation_rate", "frustration_rate", "revision_frequency")) + "\n")
    # training-time cost of removing the mask (training logs, stochastic policy, train students)
    def train_stats(path, lo, hi):
        r = [x for x in __import__("experiments.m4_common", fromlist=["read_csv"]).read_csv(path) if lo < float(x["timesteps"]) <= hi]
        return (np.mean([float(x["prereq_violation_rate"]) for x in r]), np.mean([float(x["reward"]) for x in r])) if r else (float("nan"),) * 2
    import glob
    tr = {"masked": [], "nomask": []}
    for s in seeds:
        tr["masked"].append(f"{MAIN}/logs/ppo_train_{run_tag('mixed', s, base_cfg)}.csv")
        tr["nomask"].append(glob.glob(f"{OUT}/logs/ppo_train_{run_tag('abl_nomask', s, nomask_cfg)}.csv")[0])
    L += ["## Training-time effect of masking (episode logs, stochastic policy, mean over seeds)\n",
          "| Window (env steps) | violation rate masked | violation rate no mask | train reward masked | train reward no mask |", "|---|---|---|---|---|"]
    tdata = {}
    for lo, hi in ((0, 10_000), (10_000, 25_000), (25_000, 50_200)):
        st = {k: [train_stats(pth, lo, hi) for pth in v] for k, v in tr.items()}
        tdata[f"{lo}-{hi}"] = {k: [list(map(float, x)) for x in v] for k, v in st.items()}
        L.append(f"| {lo:,}-{hi:,} | " + " | ".join(f"{np.mean([x[i] for x in st[k]]):.3f}" for i in (0, 0) for k in ()) +
                 f"{np.mean([x[0] for x in st['masked']]):.3f} | {np.mean([x[0] for x in st['nomask']]):.3f} | "
                 f"{np.mean([x[1] for x in st['masked']]):.2f} | {np.mean([x[1] for x in st['nomask']]):.2f} |")
    L.append("")
    write_json(f"{OUT}/ablation_training_effect.json", tdata)
    L += ["Note: steps_to_mastery is 60 and mastery_reach_rate 0 in every condition (no policy reaches mean true mastery 0.8 in 60 steps).",
          "Retention ratio = final true mastery / peak true mastery summed over topics (1.0 = nothing lost); forgetting events = topics forgotten during the episode.\n",
          "## Experiment B\n", HANDOFF]
    open(f"{OUT}/ablation_report.md", "w").write("\n".join(L) + "\n")
    plt = mpl()
    fig, ax = plt.subplots(2, 4, figsize=(17, 7))
    for k, m in enumerate(["cumulative_reward", "learning_gain", "prereq_violation_rate", "frustration_rate",
                           "mastery_reach_rate", "retention_ratio", "forgetting_events", "revision_frequency"]):
        x = ax.flat[k]
        names = [c[0].split(" ")[0] for c in conds]
        x.bar(range(len(conds)), [js[c[0]][m]["mean"] for c in conds], yerr=[js[c[0]][m]["ci95"] for c in conds], capsize=3,
              color=["C0", "C3", "C0", "C2", "C4", "C5"])
        x.set_xticks(range(len(conds))); x.set_xticklabels(names); x.set_title(m)
    fig.suptitle("Ablations (A1 masked, A2 no mask; C1 normal, C2 no forgetting, C3/C4 cross-evaluation)")
    fig.tight_layout(); fig.savefig(f"{OUT}/ablation_comparison.png", dpi=120); plt.close(fig)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
