"""Compute seed-by-seed test deltas vs oversample/augment and pool generation costs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS_DIR = Path("runs")
POOLS_DIR = Path("pools")
EVIDENCE_DIR = Path("evidence")
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def analyze_test_deltas():
    chosen = [
        "m1-real",
        "m1-oversample",
        "m1-augment",
        "m2-guidance-3",
        "m3-strength-0.9",
        "m3-ip-0.3",
        "m4-inpaint-one",
        "m4-outpaint-1.5",
    ]
    data = {name: load_json(RUNS_DIR / name / "test-results.json") for name in chosen}

    over_rec = np.array([s["egyptian_mau_recall"] for s in data["m1-oversample"]["seeds"]])
    aug_rec = np.array([s["egyptian_mau_recall"] for s in data["m1-augment"]["seeds"]])

    rows = []
    for name in chosen:
        rec = np.array([s["egyptian_mau_recall"] for s in data[name]["seeds"]])
        f1 = np.array([s["macro_f1"] for s in data[name]["seeds"]])
        d_over = rec - over_rec
        d_aug = rec - aug_rec
        rows.append(
            {
                "run": name,
                "recall_mean": rec.mean(),
                "recall_std": rec.std(ddof=1),
                "f1_mean": f1.mean(),
                "f1_std": f1.std(ddof=1),
                "d_over_mean": d_over.mean(),
                "d_over_min": d_over.min(),
                "d_over_max": d_over.max(),
                "d_aug_mean": d_aug.mean(),
                "d_aug_min": d_aug.min(),
                "d_aug_max": d_aug.max(),
            }
        )
    df = pd.DataFrame(rows)
    print("\n--- TEST DELTAS VS OVERSAMPLE & AUGMENT (5 SEEDS) ---")
    print(df.to_string(index=False))

    # Plot seed-by-seed deltas vs m1-augment
    synth_runs = ["m2-guidance-3", "m3-strength-0.9", "m3-ip-0.3", "m4-inpaint-one", "m4-outpaint-1.5"]
    labels = ["M2 T2I\n(cfg=3.0)", "M3 img2img\n(str=0.9)", "M3 IP-Adp\n(scale=0.3)", "M4 Inpaint\n(1 bg)", "M4 Outpaint\n(1.5x)"]
    colors = ["#27ae60", "#e67e22", "#9b59b6", "#c0392b", "#16a085"]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(synth_runs))
    for i, name in enumerate(synth_runs):
        rec = np.array([s["egyptian_mau_recall"] for s in data[name]["seeds"]])
        d_aug = rec - aug_rec
        ax.bar(i, d_aug.mean(), color=colors[i], alpha=0.85, edgecolor="black", linewidth=0.7)
        ax.scatter([i] * len(d_aug), d_aug, color="black", s=24, zorder=5, alpha=0.75)
        ax.text(
            i,
            d_aug.max() + 0.015 if d_aug.mean() >= 0 else d_aug.min() - 0.025,
            f"{d_aug.mean():+.3f}\n[{d_aug.min():+.2f}, {d_aug.max():+.2f}]",
            ha="center",
            va="bottom" if d_aug.mean() >= 0 else "top",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.axhline(0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Seed-by-Seed Δ Recall vs M1 Augment")
    ax.set_ylim(-0.25, 0.25)
    ax.set_title("Test Set Gain Over Ordinary Augmentation (5 Paired Seeds)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = EVIDENCE_DIR / "final-deltas.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def analyze_pool_costs():
    pools = [
        "m2-base",
        "m2-steps-10",
        "m2-steps-5",
        "m2-guidance-3",
        "m3-strength-0.3",
        "m3-strength-0.5",
        "m3-strength-0.7",
        "m3-strength-0.9",
        "m3-ip-0.3",
        "m3-ip-0.5",
        "m3-ip-0.7",
        "m3-ip-1.0",
        "m4-inpaint-one",
        "m4-inpaint-varied",
        "m4-outpaint-1.5",
        "m4-outpaint-2.0",
    ]
    rows = []
    for p in pools:
        manifest = POOLS_DIR / p / "manifest.jsonl"
        if not manifest.exists():
            continue
        records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        total = len(records)
        ok = sum(1 for r in records if r["status"] == "ok")
        blocked = total - ok
        secs = [r["seconds"] for r in records if r.get("seconds") is not None and r["seconds"] < 600]
        mean_s = np.mean(secs) if secs else 0.0
        est_total_min = (mean_s * total) / 60.0
        rows.append(
            {
                "pool": p,
                "total": total,
                "ok": ok,
                "blocked": blocked,
                "blocked_pct": 100.0 * blocked / total,
                "mean_sec_per_img": round(mean_s, 1),
                "est_total_min": round(est_total_min, 1),
            }
        )
    df = pd.DataFrame(rows)
    print("\n--- POOL GENERATION COSTS & FAILURE RATES ---")
    print(df.to_string(index=False))


if __name__ == "__main__":
    analyze_test_deltas()
    analyze_pool_costs()
