"""Dataset summaries and saved-output reporting for digit experiments.

These notebook helpers read saved outputs without training or inference.
"""
# Standard imports
import json
from pathlib import Path

# Third-party imports
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from IPython.display import Image, Markdown, display
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

# Local imports
from scripts.dataset.digit_dataset_config import PROJECT_ROOT
from scripts.model import digit_model_train as models
from scripts.model import digit_model_metrics as metrics
from scripts.model.digit_model_runs import load_run


def show_dataset_summary():
    """Print the number of rows and columns in the training and test datasets.

    Reads train.csv and test.csv from the project's data/raw folder into
    pandas DataFrames, then prints each DataFrame's shape as (rows, columns).

    Returns:
        None. Prints a summary for each dataset.
    """
    for label, filename in (("Training", "train.csv"), ("Test", "test.csv")):
        frame = pd.read_csv(PROJECT_ROOT / "data/raw" / filename)
        print(f"{label} shape: {frame.shape}")


def _show_run_details(run):
    """Display a saved run's training progress and validation results.

    - Display the run heading with activation, learning rate, and run ID.
    - Report the selected minimum-loss checkpoint and peak observed accuracy.
    - Display the epoch history and learning curves.
    - Display a confusion matrix using the saved validation predictions.
    - Display per-class metrics sorted by F1 score.

    Uses saved validation outputs; does not train or run the model again.

    run:
        Loaded run record containing model and training settings, epoch
        history, the selected epoch, validation labels, and saved logits.

    Returns:
        None. Prints summaries and displays tables and figures in the notebook.
    """
    # Display the run heading with activation, learning rate, and run ID.
    activation = run["model_config"]["activation"]
    rate = run["training_config"]["learning_rate"]
    display(Markdown(f"### {activation.upper()} · target {rate:g} · {run['run_id']}"))

    # Report the selected minimum-loss checkpoint and peak observed accuracy.
    peak = max(run["history"], key=lambda h: h["val_accuracy"])
    selected = run["history"][run["best_epoch"] - 1]

    min_val_output = 'Minimum Validation Loss:'
    min_val_output += f" epoch: {run['best_epoch']},"
    min_val_output += f" accuracy: {selected['val_accuracy']:.2%},"
    min_val_output += f" loss: {selected['val_loss']:.6f}"
    print(min_val_output)

    peak_val_output = 'Peak Validation Accuracy:'
    peak_val_output += f" epoch: {peak['epoch']},"
    peak_val_output += f" accuracy: {peak['val_accuracy']:.2%}"
    print(peak_val_output)

    # Display the epoch history and learning curves.
    display(pd.DataFrame(run["history"]))
    figure = models.plot_training_history(pd.DataFrame(run["history"]), run["best_epoch"], chance_reference=.1)
    display(figure)
    plt.close(figure)

    # Display a confusion matrix using the saved validation predictions.
    labels = run["labels"]
    predictions = run["logits"].argmax(1)
    matrix = confusion_matrix(labels.numpy(), predictions.numpy(), labels=list(range(10)))

    figure, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(matrix, display_labels=list(range(10))).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"{activation.upper()}, LR {rate:g} — best-checkpoint confusion matrix")
    figure.tight_layout()
    display(figure)
    plt.close(figure)

    # Display per-class metrics sorted by F1 score.
    display(metrics.build_per_class_metrics(matrix).sort_values("F1"))


def _show_sweep_overview(status: dict) -> None:
    """Display a saved sweep's title, optional settings, and completion count.

    - Select the title from the model name, using the warm-up title as a fallback.
    - Print regularization and augmentation settings when present.
    - Print the sweep status and completed runs out of the expected total.

    status:
        Parsed status.json dictionary with status and completed_runs entries.
        Missing activations or target_rates use the existing sweep defaults.

    Returns:
        None. Displays the title and prints settings and progress.
    """
    CONVENTIONAL_CNN_TITLE = "Bespoke Conventional CNN — learning-rate testing"
    WARMUP_SWEEP_TITLE = "Three-epoch warm-up sweep"
    # Fallbacks for missing status fields.
    DEFAULT_SWEEP_ACTIVATIONS = ("relu", "tanh")
    DEFAULT_SWEEP_LEARNING_RATES = (1e-6, 1e-5, 1e-4, 1e-3)

    ## deciding what to title the sweep based on the model name;
    ## if it's not "bespoke", we assume it's a warmup sweep
    model_titles = {"bespoke": CONVENTIONAL_CNN_TITLE}
    model_name = status.get("model_name")
    title = model_titles.get(model_name, WARMUP_SWEEP_TITLE)
    display(Markdown("### " + title))

    ## display optional sweep settings and the number of completed runs
    if "regularization" in status:
        print("Regularization:", status["regularization"])
    if "augmentation" in status:
        print("Training augmentation:", status["augmentation"])

    completed_run_count = len(status["completed_runs"])
    activation_count = len(status.get("activations", DEFAULT_SWEEP_ACTIVATIONS))
    learning_rate_count = len(status.get("target_rates", DEFAULT_SWEEP_LEARNING_RATES))

    total_run_count = activation_count * learning_rate_count
    print(
        "Status:", status["status"], "| completed:", completed_run_count,
        "/", total_run_count,
    )


def _show_partial_run_log(directory: Path, partial: dict) -> None:
    """Print a partial run's details and saved epoch log lines.

    directory:
        Sweep folder containing sweep.log.

    partial:
        Partial-run record containing its run_id. Uses the log section after
        the last START marker for that run ID, or the whole log if absent,
        and prints only lines beginning with "Epoch ".

    Returns:
        None. Prints the partial-run details followed by the epoch lines.
    """
    SWEEP_LOG = "sweep.log"
    print("Partial run — not a completed three-epoch result:", partial)
    log = (directory / SWEEP_LOG).read_text()
    # Take the log section after the last START marker for this run ID.
    segment = log.rsplit("START " + partial["run_id"], 1)[-1]
    print("\n".join(line for line in segment.splitlines() if line.startswith("Epoch ")))


def _show_sweep_status(directory: Path) -> dict:
    """Read a saved sweep's status and display its overview and progress.

    Read status.json from the sweep directory.

    _show_sweep_overview:
        - Display the sweep title, settings, and completion count.

    _show_partial_run_log:
        - Show the partial run's details and saved epoch log, if present.

    Then show the active run, if present, and return the loaded status.

    directory:
        Sweep folder containing status.json and any partial-run sweep.log.

    Returns:
        The loaded status dictionary, after displaying the overview and any
        partial-run epoch log and active run, in that order.
    """
    # Read sweep status and display its title, settings, and completion count.
    STATUS_JSON = "status.json"
    status = json.loads((directory / STATUS_JSON).read_text())
    _show_sweep_overview(status)

    # Show any partial run's epoch log and the active run, when present.
    if status.get("partial_run"):
        partial = status["partial_run"]
        _show_partial_run_log(directory, partial)
    if status.get("active_run"):
        print("Active:", status["active_run"])
    return status


def _show_sweep_comparison(completed_runs: list[dict], directory: Path) -> None:
    """Display completed-run records and any saved comparison plots.

    completed_runs:
        Completed-run summaries from the sweep status, displayed as a table.

    directory:
        Sweep folder containing optional learning-rate and epoch comparison PNGs.
        Existing plots are displayed in that order, after the table.

    Returns:
        None. Displays the table and any comparison images that exist.
    """
    # Display the completed-run table and any saved comparison plots.
    LEARNING_RATE_COMPARISON_PNG = "learning_rate_comparison.png"
    EPOCH_COMPARISON_PNG = "epoch_comparison.png"

    display(pd.DataFrame(completed_runs))
    for name in (LEARNING_RATE_COMPARISON_PNG, EPOCH_COMPARISON_PNG):
        if (directory / name).is_file():
            display(Image(filename=str(directory / name)))


def _show_completed_run_details(
    completed_runs: list[dict], directory: Path,
) -> list[tuple[dict, DataLoader]]:
    """Display details for verified completed runs using one validation loader.

    - Rebuild the validation loader once and SHA-256 hash its ordered images
      followed by its ordered labels.
    - Load each saved run and verify its sweep directory, validation
      fingerprint, and labels.

    _show_run_details:
        - Display the general report for each verified run.

    Return the (run, val_loader) pairs in completed-run order.

    completed_runs:
        Completed-run summaries containing validation_outputs references.

    directory:
        Sweep directory that each loaded run must belong to.

    Returns:
        Verified (run, validation_loader) pairs in completed-run order, sharing
        one rebuilt loader. Checks the ordered image/label fingerprint and
        labels before displaying each run. No training or inference is performed.
    """
    import hashlib
    # Rebuild the validation loader and calculate its dataset fingerprint.
    # Load each completed run and verify its sweep directory, fingerprint, and labels.
    train = pd.read_csv(PROJECT_ROOT / "data/raw/train.csv")

    ## get validation loader from train dataset
    ## throwaway train loader
    _, val_loader = models.build_data_loaders(train, validation_fraction=.2, batch_size=64, seed=42)

    ## we packed away images and labels in a single tensor for the validation loader,
    ## so we can hash them to verify the dataset
    images, labels = val_loader.dataset.tensors

    ## convert ordered validation images and labels to raw bytes for SHA-256 comparison with saved runs
    image_bytes = images.numpy().tobytes()
    label_bytes = labels.numpy().tobytes()
    fingerprint = hashlib.sha256(image_bytes + label_bytes).hexdigest()

    run_details = []
    for row in completed_runs:
        run = load_run(row["validation_outputs"])
        assert run["sweep_directory"] == str(directory)
        assert run["validation_sha256"] == fingerprint and torch.equal(run["labels"], labels)

        # Display each run's general report and collect its run and validation loader.
        _show_run_details(run)
        run_details.append((run, val_loader))
    return run_details


def show_results(sweep_directory=None) -> list[tuple[dict, DataLoader]]:
    """Display a saved sweep's progress and general validation results.

    If no sweep directory is given, print a selection prompt and return an empty list.

    _show_sweep_status:
        - Read status.json and display the sweep title, settings, and completion count.
        - Show any partial run's epoch log, then any active run.

    If no runs are complete, return an empty list after displaying sweep progress.

    _show_sweep_comparison:
        - Display the completed-run table and any saved learning-rate and epoch comparison plots.

    _show_completed_run_details:
        - Rebuild the validation loader once and fingerprint its ordered images and labels.
        - Load each completed run and verify its sweep directory, fingerprint, and labels.
        - Display each run's general report and return the run and shared validation loader pairs.

    sweep_directory:
        Path to the saved sweep directory containing status.json and its artifacts.
        A notebook could pass the folder path returned by `run_training_sweep`.
        This is the folder where the sweep saved its results, including `status.json`.
        Defaults to None, which prints a selection prompt and returns an empty list.

    status.json:
        Written and updated by scripts/project/sweep/digit_project_lr_activation_sweep.py while the sweep runs.
        Records the sweep settings, progress, and summaries of completed runs.
        Each completed run's validation_outputs entry identifies its separately
        saved validation output. load_run resolves that entry to the saved file,
        including supported older folder paths, and reads the run's results.

    Returns:
        A list of verified (run, validation_loader) pairs for separate project
        displays, or an empty list if no directory or completed runs are available.
        Reads saved outputs without training or model inference.
    """
    if sweep_directory is None:
        print("Select a saved sweep directory after running the experiment.")
        return []

    # Read and display sweep status, including any partial and active runs.
    directory = Path(sweep_directory)
    status = _show_sweep_status(directory)

    # Stop before completed-run reports when no completed runs are available.
    if not status["completed_runs"]:
        print("No completed validation artifacts saved yet.")
        return []

    # Display the completed-run table and any saved comparison plots.
    _show_sweep_comparison(status["completed_runs"], directory)

    # Verify and display completed runs using one rebuilt validation loader.
    return _show_completed_run_details(status["completed_runs"], directory)
