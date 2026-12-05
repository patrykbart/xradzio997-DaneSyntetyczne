"""Generate Meeting 2 summary tables and comparison plots from runs/*/results.json."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS_DIR = Path("runs")
EVIDENCE_DIR = Path("evidence")
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def load_run(name: str, filename: str = "results.json") -> dict | None:
    path = RUNS_DIR / name / filename
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_runs(run_names: list[str], filename: str = "results.json") -> pd.DataFrame:
    rows = []
    for name in run_names:
        data = load_run(name, filename)
        if not data:
            continue
        recalls = [s["egyptian_mau_recall"] for s in data["seeds"]]
        f1s = [s["macro_f1"] for s in data["seeds"]]
        accs = [s["accuracy"] for s in data["seeds"]]
        rows.append(
            {
                "run": name,
                "method": data.get("method", ""),
                "tags": data.get("tags", {}),
                "recall_mean": np.mean(recalls),
                "recall_std": np.std(recalls, ddof=1),
                "f1_mean": np.mean(f1s),
                "f1_std": np.std(f1s, ddof=1),
                "acc_mean": np.mean(accs),
                "seeds_recall": recalls,
                "seeds_f1": f1s,
            }
        )
    return pd.DataFrame(rows)


def plot_all_validation():
    runs = [
        "m1-real",
        "m1-oversample",
        "m1-augment",
        "m2-base",
        "m2-steps-10",
        "m2-steps-5",
        "m2-guidance-3",
    ]
    labels = {
        "m1-real": "M1 Real\n(Imbalanced)",
        "m1-oversample": "M1 Oversample",
        "m1-augment": "M1 Augment",
        "m2-base": "M2 Base\n(steps=30, cfg=7.5)",
        "m2-steps-10": "M2 Steps=10\n(cfg=7.5)",
        "m2-steps-5": "M2 Steps=5\n(cfg=7.5)",
        "m2-guidance-3": "M2 Guidance=3\n(steps=30)",
    }
    df = summarize_runs(runs, "results.json")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    x = np.arange(len(df))
    colors = ["#7f8c8d", "#95a5a6", "#3498db", "#e67e22", "#f39c12", "#d35400", "#27ae60"]

    for ax, metric, std_col, title in [
        (axes[0], "recall_mean", "recall_std", "Validation: Egyptian Mau Recall (5 seeds)"),
        (axes[1], "f1_mean", "f1_std", "Validation: Macro-F1 Across 8 Breeds (5 seeds)"),
    ]:
        ax.bar(
            x,
            df[metric],
            yerr=df[std_col],
            capsize=5,
            color=colors[: len(df)],
            alpha=0.88,
            edgecolor="black",
            linewidth=0.7,
        )
        for i, row in df.iterrows():
            vals = row["seeds_recall"] if metric == "recall_mean" else row["seeds_f1"]
            ax.scatter([i] * len(vals), vals, color="black", s=18, zorder=5, alpha=0.65)
            ax.text(
                i,
                row[metric] + row[std_col] + 0.015,
                f"{row[metric]:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels([labels[r] for r in df["run"]], fontsize=8.5)
        ax.set_ylim(0.35 if metric == "recall_mean" else 0.80, 1.0)
        ax.set_ylabel("Score")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Meeting 2: Text-to-Image Pools vs Meeting 1 Baselines (Validation)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = EVIDENCE_DIR / "m2-validation-comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_parameter_ablations():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # 1. Steps ablation: 5, 10, 30
    steps_df = summarize_runs(["m2-steps-5", "m2-steps-10", "m2-base"], "results.json")
    steps_vals = [5, 10, 30]
    axes[0].errorbar(
        steps_vals,
        steps_df["recall_mean"],
        yerr=steps_df["recall_std"],
        marker="o",
        capsize=5,
        linewidth=2,
        label="Egyptian Mau Recall",
        color="#e67e22",
    )
    axes[0].errorbar(
        steps_vals,
        steps_df["f1_mean"],
        yerr=steps_df["f1_std"],
        marker="s",
        capsize=5,
        linewidth=2,
        label="Macro-F1",
        color="#2980b9",
    )
    axes[0].set_xticks(steps_vals)
    axes[0].set_xlabel("Denoising Steps (--steps)")
    axes[0].set_ylabel("Validation Score")
    axes[0].set_ylim(0.70, 0.96)
    axes[0].set_title("Effect of Sampling Steps (guidance=7.5)", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # 2. Guidance ablation: 3.0 vs 7.5
    cfg_df = summarize_runs(["m2-guidance-3", "m2-base"], "results.json")
    cfg_vals = [3.0, 7.5]
    axes[1].errorbar(
        cfg_vals,
        cfg_df["recall_mean"],
        yerr=cfg_df["recall_std"],
        marker="o",
        capsize=5,
        linewidth=2,
        label="Egyptian Mau Recall",
        color="#27ae60",
    )
    axes[1].errorbar(
        cfg_vals,
        cfg_df["f1_mean"],
        yerr=cfg_df["f1_std"],
        marker="s",
        capsize=5,
        linewidth=2,
        label="Macro-F1",
        color="#2980b9",
    )
    axes[1].set_xticks(cfg_vals)
    axes[1].set_xlim(1.5, 9.0)
    axes[1].set_xlabel("Classifier-Free Guidance (--guidance)")
    axes[1].set_ylabel("Validation Score")
    axes[1].set_ylim(0.70, 0.96)
    axes[1].set_title("Effect of Guidance Scale (steps=30)", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    out = EVIDENCE_DIR / "m2-parameter-ablations.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_test_comparison():
    runs = ["m1-real", "m1-oversample", "m1-augment", "m2-guidance-3"]
    labels = {
        "m1-real": "M1 Real\n(Imbalanced)",
        "m1-oversample": "M1 Oversample",
        "m1-augment": "M1 Augment",
        "m2-guidance-3": "M2 Chosen\n(Guidance=3.0)",
    }
    df = summarize_runs(runs, "test-results.json")
    if df.empty or len(df) < 4:
        print("Skipping test comparison plot (missing test-results.json)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(df))
    colors = ["#7f8c8d", "#95a5a6", "#3498db", "#27ae60"]

    for ax, metric, std_col, title in [
        (axes[0], "recall_mean", "recall_std", "Locked Test: Egyptian Mau Recall (5 seeds)"),
        (axes[1], "f1_mean", "f1_std", "Locked Test: Macro-F1 Across 8 Breeds (5 seeds)"),
    ]:
        ax.bar(
            x,
            df[metric],
            yerr=df[std_col],
            capsize=5,
            color=colors,
            alpha=0.88,
            edgecolor="black",
            linewidth=0.7,
        )
        for i, row in df.iterrows():
            vals = row["seeds_recall"] if metric == "recall_mean" else row["seeds_f1"]
            ax.scatter([i] * len(vals), vals, color="black", s=20, zorder=5, alpha=0.65)
            ax.text(
                i,
                row[metric] + row[std_col] + 0.015,
                f"{row[metric]:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels([labels[r] for r in df["run"]], fontsize=9.5)
        ax.set_ylim(0.35 if metric == "recall_mean" else 0.80, 1.0)
        ax.set_ylabel("Score")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Meeting 2 Chosen Pool vs Meeting 1 Baselines (Locked Test Set, 240 photos)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = EVIDENCE_DIR / "m2-test-comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    val_df = summarize_runs(
        ["m1-real", "m1-oversample", "m1-augment", "m2-base", "m2-steps-10", "m2-steps-5", "m2-guidance-3"],
        "results.json",
    )
    print("\n--- VALIDATION SUMMARY ---")
    print(val_df[["run", "recall_mean", "recall_std", "f1_mean", "f1_std"]].to_string(index=False))

    test_df = summarize_runs(
        ["m1-real", "m1-oversample", "m1-augment", "m2-guidance-3"],
        "test-results.json",
    )
    print("\n--- TEST SUMMARY ---")
    print(test_df[["run", "recall_mean", "recall_std", "f1_mean", "f1_std"]].to_string(index=False))

    plot_all_validation()
    plot_parameter_ablations()
    plot_test_comparison()
