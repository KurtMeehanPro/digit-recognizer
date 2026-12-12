"""Find which ReLU or tanh setup gives the best accuracy on held-out digits.

Compare activation and learning-rate configurations using the same training
rotation angles so that it's an apples to apples comparison.

Report saved checkpoint results and peak observed accuracy.
"""
import json
from pathlib import Path

import pandas as pd
from IPython.display import display

from scripts.dataset import digit_dataset_augmentation as augmentation
from scripts.model import digit_model_experiments as model_experiments
from scripts.model import digit_model_training_options as training_options
from scripts.model.digit_model_runs import load_run
from scripts.project.sweep.digit_project_sweep_launcher import run_training_sweep


def run_augmented_comparison(*, tanh_rate, relu_rates, rotation_angles, epochs=3,
                             warmup_fraction=.1, weight_decay=0.0,
                             augmentation_seed=42, saved_groups=(), fresh=False):
    """Tanh first, then ReLU rates; reuse only explicitly matching saved runs.

    fresh=True ignores saved groups and allocates a new group per configuration.
    No training happens until this function is explicitly called by the notebook.
    """
    expected_augmentation = augmentation.rotation_configuration(0, augmentation_seed, rotation_angles)
    available = []
    if not fresh:
        for group in saved_groups:
            path = Path(group) / "status.json"
            if not path.is_file():
                continue
            status = json.loads(path.read_text())
            for row in status.get("completed_runs", []):
                run = load_run(row["validation_outputs"])
                c = run["training_config"]
                expected = {"epochs": epochs, "seed": 42, "batch_size": 64,
                            "validation_fraction": .2, "optimizer": "Adam",
                            "weight_decay": weight_decay, "augmentation": expected_augmentation,
                            "checkpoint_selection": "lowest_validation_loss"}
                if c.get("regularization", training_options.regularization_configuration()) == training_options.regularization_configuration() and run["model_config"]["model_name"] == "bespoke" and all(c.get(k) == v for k,v in expected.items()) and c["schedule"]["fraction"] == warmup_fraction and Path(run["checkpoint_path"]).is_file():
                    available.append((row, Path(group)))
    selected = []
    for activation, rate in [("tanh", tanh_rate), *(("relu", rate) for rate in relu_rates)]:
        match = next(((row, group) for row,group in available
                      if row["activation"] == activation and row["target_learning_rate"] == rate), None)
        if match:
            row, group = match
            print(f"Already completed, no retraining | {activation} | target_lr={rate:g} | validation_accuracy={row['val_accuracy']:.2%} | {row['run_id']}")
        else:
            group = run_training_sweep(epochs=epochs, learning_rates=(rate,), warmup_fraction=warmup_fraction,
                                      weight_decay=weight_decay, model_name="bespoke", activations=(activation,),
                                      rotation_angles=rotation_angles, augmentation_seed=augmentation_seed)
            row = json.loads((group / "status.json").read_text())["completed_runs"][0]
        selected.append({**row, "results_directory": str(group), "reused": match is not None})
    return selected


def show_augmented_comparison(selected):
    """Compare selected runs and return their verified (run, loader) pairs.

    Selected minimum-loss checkpoint and peak observed accuracy are distinct.
    The notebook can pass the returned pairs to project-specific displays.
    """
    if not selected:
        print("No results selected. Run the experiment/reuse cell to select matching saved runs.")
        return []
    rows=[]
    for row in selected:
        run=load_run(row["validation_outputs"])
        peak=max(run["history"],key=lambda h:h["val_accuracy"])
        rows.append({"activation":row["activation"],"learning_rate":row["target_learning_rate"],
                     "selected_epoch":run["best_epoch"],"selected_accuracy":row["val_accuracy"],
                     "selected_loss":row["val_loss"],"peak_accuracy":peak["val_accuracy"],
                     "peak_epoch":peak["epoch"],"reused":row["reused"],"run_id":row["run_id"]})
    display(pd.DataFrame(rows))
    print("Saved weights/logits use minimum validation loss. Peak epoch weights may not be retained.")
    run_details = []
    for directory in dict.fromkeys(row["results_directory"] for row in selected):
        run_details.extend(model_experiments.show_results(directory))
    return run_details
