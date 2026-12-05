import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from synthdata.balance import _MODERATE_TRANSFORM, _STRONG_TRANSFORM
from synthdata.data import image_path

RUNS_DIR = Path("runs")
EVIDENCE_DIR = Path("evidence")
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def generate_augmentation_samples():
    sample_name = "Egyptian_Mau_117"
    path = image_path(sample_name)
    orig_img = Image.open(path).convert("RGB")

    scale = 256 / min(orig_img.size)
    orig_small = orig_img.resize(
        (round(orig_img.width * scale), round(orig_img.height * scale)),
        Image.Resampling.BICUBIC,
    )

    fig, axes = plt.subplots(3, 4, figsize=(14, 10))

    axes[0, 0].imshow(orig_small)
    axes[0, 0].set_title(f"Original: {sample_name}", fontsize=11, fontweight="bold")
    axes[0, 0].axis("off")

    for col in range(1, 4):
        axes[0, col].imshow(orig_small)
        axes[0, col].set_title("Original Copy (Oversampling)", fontsize=11)
        axes[0, col].axis("off")

    for col in range(4):
        aug = _MODERATE_TRANSFORM(orig_small.copy())
        axes[1, col].imshow(aug)
        axes[1, col].set_title(f"Moderate Augment #{col + 1}", fontsize=11)
        axes[1, col].axis("off")

    for col in range(4):
        aug = _STRONG_TRANSFORM(orig_small.copy())
        axes[2, col].imshow(aug)
        axes[2, col].set_title(f"Strong Augment #{col + 1}", fontsize=11)
        axes[2, col].axis("off")

    plt.suptitle(
        "Egyptian Mau Fixes: Oversampling vs Moderate vs Strong Augmentation",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    out_path = EVIDENCE_DIR / "m1-augmentation-examples.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def load_run_data(run_name: str, filename: str = "results.json"):
    path = RUNS_DIR / run_name / filename
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_metrics_summary():
    runs = ["m1-real", "m1-oversample", "m1-augment", "m1-augment-strong"]

    val_records = []
    test_records = []

    for run in runs:
        val_data = load_run_data(run, "results.json")
        if val_data:
            for s in val_data["seeds"]:
                val_records.append(
                    {
                        "run": run,
                        "method": val_data.get("method", run),
                        "seed": s["seed"],
                        "split": "val",
                        "mau_recall": s["egyptian_mau_recall"],
                        "macro_f1": s["macro_f1"],
                        "accuracy": s.get("accuracy", np.nan),
                    }
                )

        test_data = load_run_data(run, "test-results.json")
        if test_data:
            for s in test_data["seeds"]:
                test_records.append(
                    {
                        "run": run,
                        "method": test_data.get("method", run),
                        "seed": s["seed"],
                        "split": "test",
                        "mau_recall": s["egyptian_mau_recall"],
                        "macro_f1": s["macro_f1"],
                        "accuracy": s.get("accuracy", np.nan),
                    }
                )

    df_val = pd.DataFrame(val_records)
    df_test = pd.DataFrame(test_records)
    return df_val, df_test


def plot_validation(df_val):
    runs_order = ["m1-real", "m1-oversample", "m1-augment", "m1-augment-strong"]
    labels = [
        "Real (No fix)",
        "Oversample (+55)",
        "Augment: Moderate (+55)",
        "Augment: Strong (+55)",
    ]
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    for idx, run in enumerate(runs_order):
        subset = df_val[df_val["run"] == run]
        x_vals = np.random.normal(idx, 0.04, size=len(subset))
        ax1.scatter(
            x_vals,
            subset["mau_recall"],
            color=colors[idx],
            s=70,
            alpha=0.8,
            zorder=3,
            label=labels[idx] if idx == 0 else None,
        )
        mean_val = subset["mau_recall"].mean()
        std_val = subset["mau_recall"].std()
        ax1.errorbar(
            idx,
            mean_val,
            yerr=std_val,
            fmt="D",
            color="black",
            capsize=6,
            capthick=2,
            elinewidth=2,
            markersize=8,
            zorder=4,
        )

    ax1.set_xticks(range(len(runs_order)))
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=10)
    ax1.set_ylabel("Egyptian Mau Recall (Validation)", fontsize=11, fontweight="bold")
    ax1.set_title(
        "Validation Recall on Egyptian Mau (20 photos)", fontsize=12, fontweight="bold"
    )
    ax1.set_ylim(0.3, 0.9)
    ax1.grid(True, linestyle="--", alpha=0.5, axis="y")

    for idx, run in enumerate(runs_order):
        subset = df_val[df_val["run"] == run]
        x_vals = np.random.normal(idx, 0.04, size=len(subset))
        ax2.scatter(
            x_vals,
            subset["macro_f1"],
            color=colors[idx],
            s=70,
            alpha=0.8,
            zorder=3,
        )
        mean_val = subset["macro_f1"].mean()
        std_val = subset["macro_f1"].std()
        ax2.errorbar(
            idx,
            mean_val,
            yerr=std_val,
            fmt="D",
            color="black",
            capsize=6,
            capthick=2,
            elinewidth=2,
            markersize=8,
            zorder=4,
        )

    ax2.set_xticks(range(len(runs_order)))
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=10)
    ax2.set_ylabel("Macro-F1 (All 8 Breeds)", fontsize=11, fontweight="bold")
    ax2.set_title(
        "Validation Macro-F1 across All Breeds (160 photos)",
        fontsize=12,
        fontweight="bold",
    )
    ax2.set_ylim(0.8, 0.95)
    ax2.grid(True, linestyle="--", alpha=0.5, axis="y")

    plt.suptitle(
        "Meeting 1 Validation Results: Real vs Oversample vs Augmentation (5 Seeds)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = EVIDENCE_DIR / "m1-validation-comparison.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_test(df_test):
    runs_order = ["m1-real", "m1-oversample", "m1-augment"]
    labels = ["Real (No fix)", "Oversample (+55)", "Augment: Moderate (+55)"]
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

    for idx, run in enumerate(runs_order):
        subset = df_test[df_test["run"] == run]
        x_vals = np.random.normal(idx, 0.04, size=len(subset))
        ax1.scatter(
            x_vals,
            subset["mau_recall"],
            color=colors[idx],
            s=80,
            alpha=0.85,
            zorder=3,
        )
        mean_val = subset["mau_recall"].mean()
        std_val = subset["mau_recall"].std()
        ax1.errorbar(
            idx,
            mean_val,
            yerr=std_val,
            fmt="D",
            color="black",
            capsize=6,
            capthick=2,
            elinewidth=2,
            markersize=8,
            zorder=4,
        )

    ax1.set_xticks(range(len(runs_order)))
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylabel("Egyptian Mau Recall (Test)", fontsize=11, fontweight="bold")
    ax1.set_title(
        "Test Recall on Egyptian Mau (30 photos)", fontsize=12, fontweight="bold"
    )
    ax1.set_ylim(0.35, 0.85)
    ax1.grid(True, linestyle="--", alpha=0.5, axis="y")

    for idx, run in enumerate(runs_order):
        subset = df_test[df_test["run"] == run]
        x_vals = np.random.normal(idx, 0.04, size=len(subset))
        ax2.scatter(
            x_vals,
            subset["macro_f1"],
            color=colors[idx],
            s=80,
            alpha=0.85,
            zorder=3,
        )
        mean_val = subset["macro_f1"].mean()
        std_val = subset["macro_f1"].std()
        ax2.errorbar(
            idx,
            mean_val,
            yerr=std_val,
            fmt="D",
            color="black",
            capsize=6,
            capthick=2,
            elinewidth=2,
            markersize=8,
            zorder=4,
        )

    ax2.set_xticks(range(len(runs_order)))
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_ylabel("Macro-F1 (All 8 Breeds)", fontsize=11, fontweight="bold")
    ax2.set_title(
        "Test Macro-F1 across All Breeds (240 photos)", fontsize=12, fontweight="bold"
    )
    ax2.set_ylim(0.8, 0.95)
    ax2.grid(True, linestyle="--", alpha=0.5, axis="y")

    plt.suptitle(
        "Meeting 1 Baseline Test Results (5 Seeds)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = EVIDENCE_DIR / "m1-test-comparison.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def print_markdown_tables(df_val, df_test):
    print("\n=== VALIDATION TABLE ===")
    runs = ["m1-real", "m1-oversample", "m1-augment", "m1-augment-strong"]
    for run in runs:
        sub = df_val[df_val["run"] == run].sort_values("seed")
        recalls = [f"{r:.3f}" for r in sub["mau_recall"]]
        m_rec = sub["mau_recall"].mean()
        s_rec = sub["mau_recall"].std()
        m_f1 = sub["macro_f1"].mean()
        s_f1 = sub["macro_f1"].std()
        rec_str = " | ".join(recalls)
        print(
            f"| `{run}` | {rec_str} | **{m_rec:.3f} ± {s_rec:.3f}** | "
            f"**{m_f1:.3f} ± {s_f1:.3f}** |"
        )

    print("\n=== TEST TABLE ===")
    test_runs = ["m1-real", "m1-oversample", "m1-augment", "m1-augment-strong"]
    for run in test_runs:
        sub = df_test[df_test["run"] == run].sort_values("seed")
        recalls = [f"{r:.3f}" for r in sub["mau_recall"]]
        m_rec = sub["mau_recall"].mean()
        s_rec = sub["mau_recall"].std()
        m_f1 = sub["macro_f1"].mean()
        s_f1 = sub["macro_f1"].std()
        rec_str = " | ".join(recalls)
        print(
            f"| `{run}` | {rec_str} | **{m_rec:.3f} ± {s_rec:.3f}** | "
            f"**{m_f1:.3f} ± {s_f1:.3f}** |"
        )


if __name__ == "__main__":
    generate_augmentation_samples()
    df_val, df_test = build_metrics_summary()
    plot_validation(df_val)
    plot_test(df_test)
    print_markdown_tables(df_val, df_test)
