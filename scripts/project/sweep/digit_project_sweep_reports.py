"""Write the learning-rate and activation sweep's comparison artifacts."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_comparison(directory, summaries, runs, *, target_rates, epochs, warmup_fraction):
    """Save sweep results as a CSV and two Matplotlib figures.

    - Save one summary row per completed trial.
    - Plot best-checkpoint validation metrics by learning rate and activation.
      Use side-by-side loss and accuracy panels and one line per activation.
    - Format, save, and close the learning-rate figure.
      Use a logarithmic learning-rate axis and mark chance accuracy
      (10% because uniform random guessing among the ten digits gets
      one in ten right on average).
    - Plot training and validation metrics by epoch.
      Use one row per learning rate with loss on the left and accuracy on
      the right. Color identifies activation; line style identifies the split.
    - Save and close the epoch figure.
    """
    # Save one summary row per completed trial.
    pd.DataFrame(summaries).to_csv(directory / "summary.csv", index=False)

    # Plot best-checkpoint validation metrics by learning rate and activation.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for activation, color in (("relu", "tab:blue"), ("tanh", "tab:orange")):
        rows = [row for row in summaries if row["activation"] == activation]
        if not rows:
            continue
        rates = [row["target_learning_rate"] for row in rows]
        axes[0].plot(rates, [row["val_loss"] for row in rows], marker="o", color=color, label=activation)
        axes[1].plot(rates, [row["val_accuracy"] for row in rows], marker="o", color=color, label=activation)

    # Format, save, and close the learning-rate figure.
    axes[0].set(title=f"Best validation loss — {epochs} epochs with {warmup_fraction:.0%} warm-up", ylabel="Cross-entropy loss")
    axes[1].set(title="Best-checkpoint validation accuracy", ylabel="Accuracy", ylim=(0, 1))
    axes[1].axhline(.1, color="crimson", linestyle="--", label="Chance reference (10%)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Target learning rate")
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "learning_rate_comparison.png", dpi=150)
    plt.close(fig)

    # Plot training and validation metrics by epoch.
    fig, axes = plt.subplots(len(target_rates), 2, figsize=(13, 4 * len(target_rates)), sharex=True, squeeze=False)
    for index, rate in enumerate(target_rates):
        for run in runs:
            if run["training_config"]["learning_rate"] != rate:
                continue
            activation = run["model_config"]["activation"]
            h = pd.DataFrame(run["history"])
            for split, style in (("train", "-"), ("val", "--")):
                label = f"{activation} {split}"
                color = "tab:blue" if activation == "relu" else "tab:orange"
                axes[index, 0].plot(h.epoch, h[f"{split}_loss"], style, marker="o", color=color, label=label)
                axes[index, 1].plot(h.epoch, h[f"{split}_accuracy"], style, marker="o", color=color, label=label)
        axes[index, 0].set(title=f"Target {rate:g}: loss", ylabel="Cross-entropy loss")
        axes[index, 1].set(title=f"Target {rate:g}: accuracy", ylabel="Accuracy", ylim=(0, 1))
        axes[index, 1].axhline(.1, color="crimson", linestyle=":", label="Chance reference (10%)")
        for ax in axes[index]:
            ax.set_xticks(range(1, epochs + 1))
            ax.set_xlabel("Epoch")
            ax.grid(alpha=.3)
            if ax.lines:
                ax.legend(fontsize=8)

    # Save and close the epoch figure.
    fig.tight_layout()
    fig.savefig(directory / "epoch_comparison.png", dpi=150)
    plt.close(fig)
