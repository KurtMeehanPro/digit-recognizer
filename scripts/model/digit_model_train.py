"""Provide digit classifiers and shared training/evaluation helpers."""
# Standard imports
from dataclasses import dataclass
from pathlib import Path
import math
import random

# Third-party imports
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset

# Local imports
from scripts.dataset.digit_dataset_augmentation import augment_dataset
from scripts.dataset.digit_dataset_config import PIXEL_COLUMNS
from scripts.model.digit_model_definitions import BespokeCNN_upsampling, BespokeCNN, LeNet
from scripts.model.digit_model_metrics import build_epoch_metrics
from scripts.model.digit_model_training_options import (
    linear_warmup_rate, regularization_configuration, regularized_weights,
    explicit_l2_penalty,
)


def build_model(model_name="lenet", **model_options):
    """Create a new digit classifier using the chosen model and settings.

    model_name:
        Which model to create: "lenet", "bespoke_upsampling", or "bespoke".
        Defaults to "lenet".

    model_options:
        Named settings passed to the chosen model, such as activation="tanh".
        Both bespoke models accept activation; bespoke_upsampling also accepts
        upsample_mode. LeNet does not accept any model options.

    Returns:
        A new, untrained PyTorch model ready for training or loading saved weights.
    """
    model_constructors = {
        "lenet": LeNet,
        "bespoke_upsampling": BespokeCNN_upsampling,
        "bespoke": BespokeCNN,
    }
    if model_name not in model_constructors:
        raise ValueError("model_name must be 'lenet', 'bespoke_upsampling', or 'bespoke'")
    if model_name == "lenet" and model_options:
        raise ValueError("LeNet does not accept model options")

    model = model_constructors[model_name](**model_options)
    return model


def seed_training(seed):
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_training_device():
    """Select CUDA, Apple MPS, or CPU in that order of availability."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_data_loaders(train, validation_fraction=0.2, batch_size=64, seed=42,
                       rotation_degrees=0.0, augmentation_seed=42, rotation_angles=None):
    """Normalize and split data, optionally augment the training set, and return
    training and validation loaders.

    train is a labeled pixel DataFrame. validation_fraction sets the stratified
    holdout share; batch_size controls batching; seed controls the split and
    training shuffle. Rotation options go to augment_dataset; validation
    remains unaugmented."""

    # Convert the training data to tensors and normalize pixel values to [0, 1]
    all_images = torch.tensor(
        train[PIXEL_COLUMNS].to_numpy(), dtype=torch.float32
    ).reshape(-1, 1, 28, 28) / 255.0
    all_labels = torch.tensor(train["label"].to_numpy(), dtype=torch.long)

    X_train, X_val, y_train, y_val = train_test_split(
        all_images,
        all_labels,
        test_size=validation_fraction,
        random_state=seed,
        stratify=train["label"].to_numpy(),
    )

    # Send the training dataset for optional rotations; use the returned dataset.
    originals = TensorDataset(X_train, y_train)
    dataset = augment_dataset(originals, augmentation_seed, rotation_angles,
                               rotation_degrees)

    # use the dataset to create the training loader; validation loader uses the unaugmented tensors.
    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader


def build_training_optimizer(model, learning_rate, weight_decay=0.0,
                             decoupled_weight_decay=0.0):
    """Create the optimizer for training.

    Weight decay determines which optimizer is used and how it is configured.
    Use AdamW for decoupled weight decay; otherwise use Adam.
    """
    if decoupled_weight_decay:
        if weight_decay:
            raise ValueError("Legacy coupled decay and decoupled decay cannot both be enabled")
        weights = regularized_weights(model)
        identities = {id(parameter) for parameter in weights}
        others = [parameter for parameter in model.parameters() if id(parameter) not in identities]
        return torch.optim.AdamW([{"params": weights, "weight_decay": decoupled_weight_decay},
                                  {"params": others, "weight_decay": 0.0}],
                                 lr=learning_rate, weight_decay=0.0)

    # if no decoupled decay, use legacy Adam with weight_decay applied to all parameters
    return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


def train_one_epoch(model, train_loader, loss_function, optimizer, device,
                    learning_rate_schedule=None, l2_strength=0.0, objective_metrics=None):
    """Train on every batch and return total loss and number of correct predictions.

    learning_rate_schedule is an optional iterator shared across epochs.
    Consume one rate per batch; objective_metrics records the first and last
    rates used as well as the L2 penalty total when requested.
    """
    model.train()
    train_loss_sum = 0.0
    train_correct = 0

    for batch_images, batch_labels in train_loader:
        if learning_rate_schedule is not None:
            rate = next(learning_rate_schedule)
            if objective_metrics is not None:
                objective_metrics.setdefault("learning_rate_first", rate)
                objective_metrics["learning_rate_last"] = rate
            for group in optimizer.param_groups:
                group["lr"] = rate
        batch_images = batch_images.to(device)
        batch_labels = batch_labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_images)
        loss = loss_function(logits, batch_labels)
        if l2_strength:
            penalty = explicit_l2_penalty(model, l2_strength)
            (loss.mean() + penalty).backward()
            if objective_metrics is not None:
                objective_metrics["penalty_sum"] += penalty.detach().item() * len(batch_labels)
        else:
            loss.mean().backward()
        optimizer.step()

        train_loss_sum += loss.sum().item()
        train_correct += (logits.argmax(dim=1) == batch_labels).sum().item()

    return train_loss_sum, train_correct


def validate_one_epoch(model, val_loader, loss_function, device):
    """Return validation loss total, correct count, and batches of logits and labels."""
    model.eval()
    val_loss_sum = 0.0
    val_correct = 0
    epoch_val_logits = []
    epoch_val_labels = []
    with torch.no_grad():
        for batch_images, batch_labels in val_loader:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)
            logits = model(batch_images)
            epoch_val_logits.append(logits.detach().cpu().clone())
            epoch_val_labels.append(batch_labels.detach().cpu().clone())
            loss = loss_function(logits, batch_labels)
            val_loss_sum += loss.sum().item()
            val_correct += (logits.argmax(dim=1) == batch_labels).sum().item()

    return val_loss_sum, val_correct, epoch_val_logits, epoch_val_labels


@dataclass
class _BestCheckpoints:
    """Track both selections for one training run without retaining model weights."""
    loss_path: Path
    accuracy_path: Path
    accuracy_output_path: Path
    loss: float = float("inf")
    loss_epoch: int | None = None
    loss_logits: torch.Tensor | None = None
    loss_labels: torch.Tensor | None = None
    accuracy_key: tuple[float, float] = (-float("inf"), -float("inf"))
    accuracy_output: dict | None = None


def update_best_checkpoints(model, metrics, best, epoch_val_logits, epoch_val_labels):
    """Save each improved selection from a single snapshot of this epoch."""
    # Strict comparisons keep the earlier epoch on an exact tie.
    loss = metrics["val_loss"]
    accuracy_key = (metrics["val_accuracy"], -loss)
    improves_loss = loss < best.loss
    improves_accuracy = accuracy_key > best.accuracy_key
    if not (improves_loss or improves_accuracy):
        return

    weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    logits = torch.cat(epoch_val_logits)
    labels = torch.cat(epoch_val_labels)

    if improves_loss:
        torch.save(weights, best.loss_path)
        best.loss = loss
        best.loss_epoch = metrics["epoch"]
        best.loss_logits = logits
        best.loss_labels = labels

    if improves_accuracy:
        torch.save(weights, best.accuracy_path)
        best.accuracy_key = accuracy_key
        best.accuracy_output = {
            "checkpoint_path": str(best.accuracy_path.resolve()),
            "checkpoint_selection": "highest_validation_accuracy",
            "best_epoch": metrics["epoch"],
            "metrics": dict(metrics),
            "logits": logits,
            "labels": labels,
        }
        torch.save(best.accuracy_output, best.accuracy_output_path)


def _finalize_checkpoints(model, best, history, device):
    """Complete the accuracy record and restore the loss-selected model."""
    if best.accuracy_output is None:
        raise RuntimeError("No validation accuracy checkpoint was selected")
    best.accuracy_output["history"] = history
    torch.save(best.accuracy_output, best.accuracy_output_path)
    model.load_state_dict(torch.load(best.loss_path, map_location=device, weights_only=True))
    model.eval()
    print(f"Restored epoch {best.loss_epoch}: validation loss {best.loss:.4f}")
    print(f"Best weights saved to: {best.loss_path}")
    print(f"Highest-accuracy weights saved to: {best.accuracy_path}")
    return model, history, best.loss_epoch, best.loss_logits, best.loss_labels


def train_model(model, train_loader, val_loader, loss_function,
                epochs, checkpoint_path, learning_rate=0.001,
                warmup_fraction=0.0, weight_decay=0.0,
                l2_strength=0.0, decoupled_weight_decay=0.0):
    """Train a classifier, restore its best validation-loss weights, and return metrics.

    The loss function must return a tensor containing the individual loss values,
    one for each image in the batch.
    Labels must be integer class indices.
    Also return the best epoch's validation logits and matching labels on CPU,
    in validation-loader order. The return value and restored model remain loss-selected.
    Also save <checkpoint stem>_accuracy.pt and <checkpoint stem>_accuracy_output.pt
    beside checkpoint_path: highest-accuracy weights and matching validation scores.
    Accuracy ties prefer lower validation loss, then the earlier epoch. Existing
    checkpoint/output files are never overwritten by a new training call.
    Optional linear warmup covers ceil(warmup_fraction * total optimizer steps),
    followed by a constant rate. Defaults preserve the original training path.
    Explicit L2 adds lambda/2 * sum(weight**2) to mean training CE only.
    AdamW decay is separate; both exclude biases. train_loss/val_loss remain CE;
    train_objective includes L2, but decoupled decay is not a loss penalty.
    """
    regularization_configuration(l2_strength, decoupled_weight_decay)
    if l2_strength and weight_decay:
        raise ValueError("Explicit L2 cannot be combined with legacy coupled decay")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if not math.isfinite(warmup_fraction) or not 0 <= warmup_fraction <= 1:
        raise ValueError("warmup_fraction must be between zero and one")

    # Validate the rate even when warmup is disabled.
    next(linear_warmup_rate(learning_rate, 0))
    total_steps = epochs * len(train_loader)
    if total_steps == 0:
        raise ValueError("Training loader must contain at least one batch")
    warmup_steps = math.ceil(warmup_fraction * total_steps)
    # One generator spans all epochs; logging must not advance it.
    schedule = linear_warmup_rate(learning_rate, warmup_steps) if warmup_steps else None

    device = get_training_device()
    print(f"Training device: {device}", flush=True)
    model = model.to(device)

    optimizer = build_training_optimizer(model, learning_rate, weight_decay, decoupled_weight_decay)

    checkpoint_path = Path(checkpoint_path)
    accuracy_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_accuracy.pt")
    accuracy_output_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_accuracy_output.pt")
    for path in (checkpoint_path, accuracy_path, accuracy_output_path):
        if path.exists():
            raise FileExistsError(f"Training needs fresh checkpoint paths: {path}")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history = []
    best = _BestCheckpoints(checkpoint_path, accuracy_path, accuracy_output_path)

    # below we will assume each loader processes every image in its dataset once per epoch.
    train_count = len(train_loader.dataset)
    val_count = len(val_loader.dataset)

    # Training loop for each epoch
    for epoch in range(1, epochs + 1):
        objective_metrics = {"penalty_sum": 0.0}
        train_loss_sum, train_correct = train_one_epoch(
            model, train_loader, loss_function, optimizer, device,
            learning_rate_schedule=schedule,
            l2_strength=l2_strength, objective_metrics=objective_metrics,
        )
        val_loss_sum, val_correct, epoch_val_logits, epoch_val_labels = validate_one_epoch(
            model, val_loader, loss_function, device,
        )

        metrics = build_epoch_metrics(
            epoch, train_loss_sum, val_loss_sum, train_correct,
            val_correct, train_count, val_count,
        )

        if l2_strength or decoupled_weight_decay:
            metrics["train_l2_penalty"] = objective_metrics["penalty_sum"] / train_count
            metrics["train_objective"] = metrics["train_loss"] + metrics["train_l2_penalty"]

        if warmup_steps:
            metrics["learning_rate_first"] = objective_metrics["learning_rate_first"]
            metrics["learning_rate_last"] = objective_metrics["learning_rate_last"]
            metrics["optimizer_steps_completed"] = epoch * len(train_loader)
        history.append(metrics)

        update_best_checkpoints(model, metrics, best, epoch_val_logits, epoch_val_labels)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {metrics['train_loss']:.4f}, accuracy {metrics['train_accuracy']:.2%} | "
            f"val loss {metrics['val_loss']:.4f}, accuracy {metrics['val_accuracy']:.2%}",
            flush=True,
        )

    return _finalize_checkpoints(model, best, history, device)


def plot_training_history(history_df, best_epoch, chance_reference=None):
    """Return a figure comparing training and validation loss and accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for column, label in [("train_loss", "Training"), ("val_loss", "Validation")]:
        axes[0].plot(history_df["epoch"], history_df[column], marker="o", label=label)
    for column, label in [("train_accuracy", "Training"), ("val_accuracy", "Validation")]:
        axes[1].plot(history_df["epoch"], history_df[column], marker="o", label=label)
    axes[0].set(title="Cross-entropy loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Classification accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    if chance_reference is not None:
        axes[1].axhline(chance_reference, color="crimson", linestyle="--", linewidth=2.2,
                        label=f"Chance reference ({chance_reference:.0%})", zorder=5)
        axes[1].annotate(f"{chance_reference:.0%} chance", xy=(1, chance_reference),
                         xytext=(1.2, chance_reference + 0.08), color="crimson",
                         arrowprops={"arrowstyle": "->", "color": "crimson"},
                         bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    for ax in axes:
        ax.axvline(best_epoch, color="gray", linestyle="--", label="Best validation loss")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def inspect_last_validation_prediction(best_val_logits, best_val_labels):
    """Return the last validation image's label, prediction, and ten output scores."""
    import pandas as pd

    logits = best_val_logits[-1].detach().cpu()
    actual_digit = best_val_labels[-1].item()
    predicted_digit = logits.argmax().item()
    scores = pd.DataFrame({
        "Digit": range(len(logits)),
        "Logit": logits.tolist(),
        "Probability": logits.softmax(dim=0).tolist(),
    }).set_index("Digit")
    return actual_digit, predicted_digit, scores
