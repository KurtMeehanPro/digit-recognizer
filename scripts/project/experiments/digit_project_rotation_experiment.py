"""Find which training-image rotation range gives the best accuracy on held-out digits.

Compare ranges, including an unrotated baseline when selected, while holding
learning rate and activation fixed. Show the saved validation results.
"""
import json
from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display

from scripts.model import digit_model_experiments as model_experiments
from scripts.project.sweep.digit_project_sweep_launcher import run_training_sweep


def run_rotation_experiment(*, rotation_ranges, epochs=3, learning_rate=.0001,
                            warmup_fraction=.1, weight_decay=0.0,
                            augmentation_seed=42, result_directories=None, activation="tanh"):
    """Explicit manual execution only; separate unique artifact group per range.

    Mutates the supplied map as each group completes so earlier results remain
    selectable if a later trial is interrupted. No model or validation changes.
    """
    selected = result_directories if result_directories is not None else {}
    for degrees in rotation_ranges:
        print(f"Training rotation range: ±{degrees:g}° (0 = unaugmented baseline)")
        selected[degrees] = run_training_sweep(
            epochs=epochs, learning_rates=(learning_rate,), warmup_fraction=warmup_fraction,
            weight_decay=weight_decay, model_name="bespoke", activations=(activation,),
            rotation_degrees=degrees, augmentation_seed=augmentation_seed,
            sweep_directory=selected.get(degrees))
    return selected


def show_rotation_results(result_directories):
    """Read-only comparison table plus existing detailed reports; no inference."""
    rows = []
    for degrees, directory in result_directories.items():
        status = json.loads((Path(directory) / "status.json").read_text())
        for run in status["completed_runs"]:
            rows.append({"rotation_degrees": degrees, **run})
    if not rows:
        print("No augmentation experiment has been run. Proposed ranges are settings, not results.")
        return
    display(pd.DataFrame(rows))
    for degrees, directory in result_directories.items():
        display(Markdown(f"## Training rotations ±{degrees:g}°"))
        model_experiments.show_results(directory)
