"""
Collect the results of all runs into one table and one figure.

    python compare.py
writes results/summary.md and results/summary.png
"""

import os
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

ORDER = ["finetune", "ewc", "replay", "replay_kd", "replay_kd_ewc", "improved", "joint",
         "improved_noewc", "improved_la", "joint_fixed", "frozen_ncm", "frozen_head", "frozen_joint"]


def fmt(x):
    return "-" if x is None else f"{x:.1f}"


def load_runs():
    runs = []
    for path in glob.glob(os.path.join(config.RESULTS_DIR, "*", "history.json")):
        with open(path) as f:
            h = json.load(f)
        if "final" in h:
            runs.append(h)
    key = lambda h: (ORDER.index(h["args"]["run"]) if h["args"]["run"] in ORDER else 99, h["run"])
    return sorted(runs, key=key)


def main():
    runs = load_runs()
    if not runs:
        print("No finished runs found in", config.RESULTS_DIR)
        return

    lines = [
        "| Run | Backbone | Size | Frozen | Replay | KD | EWC | Logit adj. | Avg accuracy (%) | Avg forgetting (points) | Balanced acc (%) | Macro F1 (%) | Minutes |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for h in runs:
        o, f = h["options"], h["final"]
        yes = lambda k: "yes" if o.get(k) else ""
        backbone = h["args"].get("backbone", "densenet201")
        size = h.get("input_size", 224)
        lines.append(f"| {h['run']} | {backbone} | {size} | {yes('frozen')} | {yes('replay')} | {yes('kd')} | {yes('ewc')} | {yes('logit_adjust')} | {fmt(f['avg_acc'])} | "
                     f"{fmt(f['avg_forgetting'])} | {fmt(f['test_balanced_acc'])} | {fmt(f['test_macro_f1'])} | "
                     f"{f['total_minutes']} |")

    lines.append("\nAvg accuracy: mean test accuracy over the 4 tasks after the last task.")
    lines.append("Avg forgetting: mean drop from each task's best accuracy to its final accuracy (last task excluded).")
    lines.append("Balanced acc and macro F1: all 8 classes together, after the last task.\n")

    for h in runs:
        lines.append(f"### {h['run']}\n")
        lines.append("| After task | " + " | ".join(f"Task {j}" for j in range(config.NUM_TASKS)) + " |")
        lines.append("|---|" + "---|" * config.NUM_TASKS)
        for i, row in enumerate(h["test_acc_matrix"]):
            cells = [fmt(a) for a in row] + [""] * (config.NUM_TASKS - len(row))
            label = "all (joint)" if h["options"].get("joint") else str(i)
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[:len(runs) + 2]))

    # Average accuracy over the tasks seen so far, after each task
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for h in runs:
        if h["options"].get("joint"):
            ax.axhline(h["final"]["avg_acc"], linestyle="--", color="grey", label=f"{h['run']} (all at once)")
            continue
        ys = [sum(r) / len(r) for r in h["test_acc_matrix"]]
        ax.plot(range(1, len(ys) + 1), ys, marker="o", label=h["run"])
    ax.set_xlabel("Tasks learned")
    ax.set_ylabel("Average test accuracy on tasks seen so far (%)")
    ax.set_xticks(range(1, config.NUM_TASKS + 1))
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, "summary.png"), dpi=150)
    print(f"\nSaved {config.RESULTS_DIR}/summary.md and summary.png")


if __name__ == "__main__":
    main()
