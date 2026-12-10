import argparse
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from config import (
    BASELINE_SWEEP_PATH,
    MAX_COST_PER_1000,
    MAX_MISROUTE_AMONG_AUTO,
    MIN_AUTO_SHARE,
    SELECTED_THRESHOLD,
    TRADEOFF_CHART_PATH,
)


def plot_tradeoff(sweep_path, out_path, selected_th):
    if not sweep_path.exists():
        sys.exit(f"STOP: Sweep file not found at {sweep_path}. Run src/baseline.py first.")

    df = pd.read_csv(sweep_path).sort_values("threshold")
    th = df["threshold"].values

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
    fig.suptitle(
        "TF-IDF + Logistic Regression: Validation Operating-Point Trade-Off",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Automation Share vs >= 70% limit
    ax = axes[0, 0]
    ax.plot(th, df["auto_share"] * 100.0, marker="o", color="#1f77b4", linewidth=2, label="Auto-routed (%)")
    ax.axhline(MIN_AUTO_SHARE * 100.0, color="#d62728", linestyle="--", linewidth=1.2, label="Client min (70%)")
    ax.axvline(selected_th, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Chosen ({selected_th:.2f})")
    ax.set_title("1. Automation Coverage")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Messages Auto-Routed (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Misroute Rate among Auto-Routed vs <= 3% limit
    ax = axes[0, 1]
    ax.plot(th, df["mis_rate"] * 100.0, marker="o", color="#ff7f0e", linewidth=2, label="Misroute rate (%)")
    ax.axhline(MAX_MISROUTE_AMONG_AUTO * 100.0, color="#d62728", linestyle="--", linewidth=1.2, label="Client max (3%)")
    ax.axvline(selected_th, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Chosen ({selected_th:.2f})")
    ax.set_title("2. Misroutes Among Auto-Routed")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Misroute Rate (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Fraud Missed & OOS Auto-Routed vs Client Limits
    ax = axes[1, 0]
    fraud_limit = int(df["fraud_limit"].iloc[0])
    oos_limit = int(df["oos_limit"].iloc[0])
    ax.plot(th, df["fraud_missed"], marker="s", color="#d62728", linewidth=2, label=f"Fraud missed (limit <= {fraud_limit})")
    ax.plot(th, df["oos_auto"], marker="^", color="#9467bd", linewidth=2, label=f"OOS auto-routed (limit <= {oos_limit})")
    ax.axhline(fraud_limit, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axhline(oos_limit, color="#9467bd", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(selected_th, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Chosen ({selected_th:.2f})")
    ax.set_title("3. Safety Guardrails (Fraud & OOS)")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Message Count on Val")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Cost per 1,000 Messages vs < Rs 12,000 limit
    ax = axes[1, 1]
    ax.plot(th, df["cost_per_1000"], marker="o", color="#17becf", linewidth=2, label="Estimated cost (Rs / 1k)")
    ax.axhline(MAX_COST_PER_1000, color="#d62728", linestyle="--", linewidth=1.2, label="All-human baseline (Rs 12,000)")
    ax.axvline(selected_th, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Chosen ({selected_th:.2f})")
    ax.set_title("4. Economics (Cost per 1,000 Messages)")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Cost (Rs per 1,000 msgs)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved trade-off chart to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Regenerate baseline threshold trade-off chart.")
    parser.add_argument("--sweep", type=Path, default=BASELINE_SWEEP_PATH)
    parser.add_argument("--out", type=Path, default=TRADEOFF_CHART_PATH)
    parser.add_argument("--selected", type=float, default=SELECTED_THRESHOLD)
    args = parser.parse_args()

    plot_tradeoff(args.sweep, args.out, args.selected)


if __name__ == "__main__":
    main()