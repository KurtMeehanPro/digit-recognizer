"""Select saved Notebook 03 sweeps without starting or modifying a run."""

import hashlib
import json
import pickle
from pathlib import Path

from scripts.dataset.digit_dataset_augmentation import rotation_configuration
from scripts.dataset.digit_dataset_config import PIXEL_COLUMNS
from scripts.model.digit_model_runs import load_run
from scripts.model.digit_model_training_options import regularization_configuration


def select_sweep(
    project_root, *, epochs, learning_rates, activations, warmup_fraction,
    weight_decay, seed, validation_fraction, batch_size, upsample_mode,
    force_fresh=False, resume_directory=None,
):
    """Return (directory, complete), or (None, False) to start a new sweep."""
    if force_fresh:
        if resume_directory is not None:
            raise ValueError("Clear the resume directory to force a fresh run.")
        return None, False

    root = Path(project_root)
    experiments = root / "data/runs/experiments"
    expected = {
        "model_name": "bespoke_upsampling",
        "epochs_per_run": epochs,
        "target_rates": list(learning_rates),
        "activations": list(activations),
        "warmup_fraction": warmup_fraction,
        "weight_decay": weight_decay,
        "augmentation": rotation_configuration(),
        "regularization": regularization_configuration(),
    }
    pairs = {(rate, activation) for rate in learning_rates for activation in activations}
    explicit = resume_directory is not None
    if explicit:
        selected = Path(resume_directory)
        if not selected.is_absolute():
            selected = root / selected
        if selected.resolve().parent != experiments.resolve():
            raise ValueError("Choose a saved sweep folder under data/runs/experiments.")
        status_paths = [selected / "status.json"]
    else:
        status_paths = sorted(experiments.glob("*/status.json"))

    matches = []
    dataset_hash = None
    for status_path in status_paths:
        directory = status_path.parent
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if not isinstance(status, dict):
                raise ValueError("Invalid sweep status")
        except (OSError, ValueError) as exc:
            if explicit:
                raise ValueError(f"Cannot read {status_path}. Choose a saved sweep containing status.json.") from exc
            continue  # No readable metadata to identify the experiment.
        if any(status.get(key) != value for key, value in expected.items()):
            if explicit:
                raise ValueError(f"Saved sweep settings do not match: {directory.name}.")
            continue

        saved_pairs = set()
        display_directory = directory
        same_dataset = True
        try:
            for row in status["completed_runs"]:
                pair = (row["target_learning_rate"], row["activation"])
                if pair not in pairs or pair in saved_pairs:
                    raise ValueError("Unexpected or duplicate completed trial")
                run = load_run(row["validation_outputs"], root=root)
                checkpoint = Path(run["checkpoint_path"])
                run_directory = Path(run["sweep_directory"])
                if not run_directory.samefile(directory) or not checkpoint.is_file() or not checkpoint.stat().st_size:
                    raise ValueError("Wrong sweep or missing checkpoint")
                model, config = run["model_config"], run["training_config"]
                required = {
                    "epochs": epochs, "seed": seed, "validation_fraction": validation_fraction,
                    "batch_size": batch_size, "learning_rate": pair[0], "optimizer": "Adam",
                    "weight_decay": weight_decay,
                    "checkpoint_selection": "lowest_validation_loss",
                }
                if (model != {"model_name": expected["model_name"], "activation": pair[1], "upsample_mode": upsample_mode}
                        or any(config.get(key) != value for key, value in required.items())
                        or config.get("augmentation", rotation_configuration()) != expected["augmentation"]
                        or config.get("regularization", regularization_configuration()) != expected["regularization"]
                        or config["schedule"]["fraction"] != warmup_fraction
                        or len(run["history"]) != epochs):
                    raise ValueError("Saved trial settings do not match")
                if dataset_hash is None:
                    import pandas as pd
                    train = pd.read_csv(root / "data/raw/train.csv")
                    dataset_hash = hashlib.sha256(train[["label", *PIXEL_COLUMNS]].to_numpy().tobytes()).hexdigest()
                same_dataset &= run["dataset_sha256"] == dataset_hash
                saved_pairs.add(pair)
                # The existing reporter compares the stored path string exactly.
                display_directory = run_directory
            complete = saved_pairs == pairs
            if status.get("status") == "completed" and not complete:
                raise ValueError("Completed sweep is missing trials")
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            raise ValueError(f"Cannot reuse {directory.name}: {exc}. Select another sweep or force a fresh run.") from exc

        if not same_dataset:
            if explicit:
                raise ValueError(f"Saved sweep used different training data: {directory.name}.")
            continue
        matches.append((display_directory, complete))

    if len(matches) > 1:
        names = ", ".join(directory.name for directory, _ in matches)
        raise ValueError(f"Multiple matching sweeps: {names}. Set RESUME_SWEEP_DIRECTORY to choose one.")
    return matches[0] if matches else (None, False)
