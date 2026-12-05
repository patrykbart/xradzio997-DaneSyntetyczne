"""Generate Meeting 3 sweep plots, test comparison plots, and summary tables."""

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


def plot_sweeps():
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    baselines = summarize_runs(["m1-real", "m1-augment", "m2-guidance-3"], "results.json").set_index("run")

    # 1. img2img sweep
    img_runs = ["m3-strength-0.3", "m3-strength-0.5", "m3-strength-0.7", "m3-strength-0.9"]
    img_df = summarize_runs(img_runs, "results.json")
    strengths = [0.3, 0.5, 0.7, 0.9]

    axes[0].errorbar(
        strengths,
        img_df["recall_mean"],
        yerr=img_df["recall_std"],
        marker="o",
        capsize=5,
        linewidth=2.2,
        color="#e67e22",
        label="img2img (Egyptian Mau Recall)",
    )
    axes[0].errorbar(
        strengths,
        img_df["f1_mean"],
        yerr=img_df["f1_std"],
        marker="s",
        capsize=5,
        linewidth=2.0,
        color="#2980b9",
        label="img2img (Macro-F1)",
    )
    axes[0].axhline(baselines.loc["m2-guidance-3", "recall_mean"], color="#27ae60", linestyle="--", linewidth=1.5, label="M2 Best Recall (0.830)")
    axes[0].axhline(baselines.loc["m1-augment", "recall_mean"], color="#3498db", linestyle=":", linewidth=1.5, label="M1 Augment Recall (0.700)")
    axes[0].set_xticks(strengths)
    axes[0].set_xlabel("img2img --strength (0 = copy, 1 = new image)")
    axes[0].set_ylabel("Validation Score")
    axes[0].set_ylim(0.60, 0.96)
    axes[0].set_title("img2img Sweep (5 seeds)", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right", fontsize=8.5)

    # 2. ip-adapter sweep
    ip_runs = ["m3-ip-0.3", "m3-ip-0.5", "m3-ip-0.7", "m3-ip-1.0"]
    ip_df = summarize_runs(ip_runs, "results.json")
    scales = [0.3, 0.5, 0.7, 1.0]

    axes[1].errorbar(
        scales,
        ip_df["recall_mean"],
        yerr=ip_df["recall_std"],
        marker="o",
        capsize=5,
        linewidth=2.2,
        color="#9b59b6",
        label="IP-Adapter (Egyptian Mau Recall)",
    )
    axes[1].errorbar(
        scales,
        ip_df["f1_mean"],
        yerr=ip_df["f1_std"],
        marker="s",
        capsize=5,
        linewidth=2.0,
        color="#2980b9",
        label="IP-Adapter (Macro-F1)",
    )
    axes[1].axhline(baselines.loc["m2-guidance-3", "recall_mean"], color="#27ae60", linestyle="--", linewidth=1.5, label="M2 Best Recall (0.830)")
    axes[1].axhline(baselines.loc["m1-augment", "recall_mean"], color="#3498db", linestyle=":", linewidth=1.5, label="M1 Augment Recall (0.700)")
    axes[1].set_xticks(scales)
    axes[1].set_xlabel("IP-Adapter --ip-adapter-scale (0 = text only, 1 = photo dominant)")
    axes[1].set_ylabel("Validation Score")
    axes[1].set_ylim(0.60, 0.96)
    axes[1].set_title("IP-Adapter Sweep (5 seeds)", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower left", fontsize=8.5)

    plt.suptitle("Meeting 3: Closeness to Training Photos vs Validation Performance", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    out = EVIDENCE_DIR / "m3-sweeps.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_test_comparison():
    runs = ["m1-real", "m1-oversample", "m1-augment", "m2-guidance-3", "m3-strength-0.9", "m3-ip-0.3"]
    labels = {
        "m1-real": "M1 Real",
        "m1-oversample": "M1 Oversample",
        "m1-augment": "M1 Augment",
        "m2-guidance-3": "M2 T2I\n(cfg=3.0)",
        "m3-strength-0.9": "M3 img2img\n(str=0.9)",
        "m3-ip-0.3": "M3 IP-Adapter\n(scale=0.3)",
    }
    df = summarize_runs(runs, "test-results.json")
    if len(df) < 6:
        print("Missing some test-results.json files")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(df))
    colors = ["#7f8c8d", "#95a5a6", "#3498db", "#27ae60", "#e67e22", "#9b59b6"]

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
        ax.set_xticklabels([labels[r] for r in df["run"]], fontsize=9)
        ax.set_ylim(0.35 if metric == "recall_mean" else 0.80, 1.0)
        ax.set_ylabel("Score")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Meetings 1–3 Comparison on Locked Test Set (240 photos)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    out = EVIDENCE_DIR / "m3-test-comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    val_runs = [
        "m1-real", "m1-oversample", "m1-augment", "m2-guidance-3",
        "m3-strength-0.3", "m3-strength-0.5", "m3-strength-0.7", "m3-strength-0.9",
        "m3-ip-0.3", "m3-ip-0.5", "m3-ip-0.7", "m3-ip-1.0",
    ]
    val_df = summarize_runs(val_runs, "results.json")
    print("\n--- MEETING 3 VALIDATION SUMMARY ---")
    print(val_df[["run", "recall_mean", "recall_std", "f1_mean", "f1_std"]].to_string(index=False))

    test_runs = ["m1-real", "m1-oversample", "m1-augment", "m2-guidance-3", "m3-strength-0.9", "m3-ip-0.3"]
    test_df = summarize_runs(test_runs, "test-results.json")
    print("\n--- MEETING 3 TEST SUMMARY ---")
    print(test_df[["run", "recall_mean", "recall_std", "f1_mean", "f1_std"]].to_string(index=False))

    plot_sweeps()
    plot_test_comparison()
