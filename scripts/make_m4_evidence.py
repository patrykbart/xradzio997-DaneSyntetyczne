"""Generate Meeting 4 comparison plots and Final Comparison across Meetings 1-4."""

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


def plot_m4_validation():
    runs = [
        "m1-real",
        "m1-augment",
        "m2-guidance-3",
        "m3-strength-0.9",
        "m3-ip-0.3",
        "m4-inpaint-one",
        "m4-inpaint-varied",
        "m4-outpaint-1.5",
        "m4-outpaint-2.0",
    ]
    labels = {
        "m1-real": "M1 Real",
        "m1-augment": "M1 Augment",
        "m2-guidance-3": "M2 T2I\n(cfg=3.0)",
        "m3-strength-0.9": "M3 img2img\n(str=0.9)",
        "m3-ip-0.3": "M3 IP-Adp\n(scale=0.3)",
        "m4-inpaint-one": "M4 Inpaint\n(1 bg)",
        "m4-inpaint-varied": "M4 Inpaint\n(5 bgs)",
        "m4-outpaint-1.5": "M4 Outpaint\n(1.5x)",
        "m4-outpaint-2.0": "M4 Outpaint\n(2.0x)",
    }
    df = summarize_runs(runs, "results.json")

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))
    x = np.arange(len(df))
    colors = ["#7f8c8d", "#3498db", "#27ae60", "#e67e22", "#9b59b6", "#c0392b", "#e74c3c", "#16a085", "#1abc9c"]

    for ax, metric, std_col, title in [
        (axes[0], "recall_mean", "recall_std", "Validation: Egyptian Mau Recall (5 seeds)"),
        (axes[1], "f1_mean", "f1_std", "Validation: Macro-F1 Across 8 Breeds (5 seeds)"),
    ]:
        ax.bar(
            x,
            df[metric],
            yerr=df[std_col],
            capsize=4,
            color=colors,
            alpha=0.88,
            edgecolor="black",
            linewidth=0.7,
        )
        for i, row in df.iterrows():
            vals = row["seeds_recall"] if metric == "recall_mean" else row["seeds_f1"]
            ax.scatter([i] * len(vals), vals, color="black", s=16, zorder=5, alpha=0.65)
            ax.text(
                i,
                row[metric] + row[std_col] + 0.014,
                f"{row[metric]:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels([labels[r] for r in df["run"]], fontsize=8.2)
        ax.set_ylim(0.35 if metric == "recall_mean" else 0.80, 1.0)
        ax.set_ylabel("Score")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Meeting 4: Background/Framing Edits vs New-Cat Generation (Validation)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    out = EVIDENCE_DIR / "m4-validation-comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_final_test_comparison():
    runs = [
        "m1-real",
        "m1-oversample",
        "m1-augment",
        "m2-guidance-3",
        "m3-strength-0.9",
        "m3-ip-0.3",
        "m4-inpaint-one",
        "m4-outpaint-1.5",
    ]
    labels = {
        "m1-real": "M1 Real",
        "m1-oversample": "M1 Oversample",
        "m1-augment": "M1 Augment",
        "m2-guidance-3": "M2 T2I\n(cfg=3.0)",
        "m3-strength-0.9": "M3 img2img\n(str=0.9)",
        "m3-ip-0.3": "M3 IP-Adp\n(scale=0.3)",
        "m4-inpaint-one": "M4 Inpaint\n(1 bg)",
        "m4-outpaint-1.5": "M4 Outpaint\n(1.5x)",
    }
    df = summarize_runs(runs, "test-results.json")
    if len(df) < 8:
        print(f"Missing some test-results.json files (found {len(df)})")
        return

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))
    x = np.arange(len(df))
    colors = ["#7f8c8d", "#95a5a6", "#3498db", "#27ae60", "#e67e22", "#9b59b6", "#c0392b", "#16a085"]

    for ax, metric, std_col, title in [
        (axes[0], "recall_mean", "recall_std", "Locked Test: Egyptian Mau Recall (5 seeds)"),
        (axes[1], "f1_mean", "f1_std", "Locked Test: Macro-F1 Across 8 Breeds (5 seeds)"),
    ]:
        ax.bar(
            x,
            df[metric],
            yerr=df[std_col],
            capsize=4,
            color=colors,
            alpha=0.88,
            edgecolor="black",
            linewidth=0.7,
        )
        for i, row in df.iterrows():
            vals = row["seeds_recall"] if metric == "recall_mean" else row["seeds_f1"]
            ax.scatter([i] * len(vals), vals, color="black", s=16, zorder=5, alpha=0.65)
            ax.text(
                i,
                row[metric] + row[std_col] + 0.014,
                f"{row[metric]:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels([labels[r] for r in df["run"]], fontsize=8.5)
        ax.set_ylim(0.35 if metric == "recall_mean" else 0.80, 1.0)
        ax.set_ylabel("Score")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Final Comparison Across Meetings 1–4 (Locked Test Set, 240 photos)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    out = EVIDENCE_DIR / "final-test-comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    val_runs = [
        "m1-real", "m1-oversample", "m1-augment", "m2-guidance-3",
        "m3-strength-0.9", "m3-ip-0.3",
        "m4-inpaint-one", "m4-inpaint-varied", "m4-outpaint-1.5", "m4-outpaint-2.0",
    ]
    val_df = summarize_runs(val_runs, "results.json")
    print("\n--- MEETING 4 VALIDATION SUMMARY ---")
    print(val_df[["run", "recall_mean", "recall_std", "f1_mean", "f1_std"]].to_string(index=False))

    test_runs = [
        "m1-real", "m1-oversample", "m1-augment", "m2-guidance-3",
        "m3-strength-0.9", "m3-ip-0.3", "m4-inpaint-one", "m4-outpaint-1.5",
    ]
    test_df = summarize_runs(test_runs, "test-results.json")
    print("\n--- FINAL TEST SUMMARY ---")
    print(test_df[["run", "recall_mean", "recall_std", "f1_mean", "f1_std"]].to_string(index=False))

    plot_m4_validation()
    plot_final_test_comparison()
