"""Run or resume comparable learning-rate and activation trials for Digit Recognizer."""
import os
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback
from uuid import uuid4
from zoneinfo import ZoneInfo

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# Keep the original script path usable; the CLI owns argument parsing.
if __name__ == "__main__":
    from scripts.project.sweep.digit_project_sweep_cli import main

    raise SystemExit(main())

from scripts.project.sweep.digit_project_sweep_lock import exclusive_sweep_lock

import numpy as np
import pandas as pd
import sklearn
import torch

from scripts.dataset.digit_dataset_config import PIXEL_COLUMNS, PROJECT_ROOT
from scripts.dataset.digit_dataset_augmentation import rotation_configuration
from scripts.model.digit_model_training_options import linear_warmup_rate, regularization_configuration
from scripts.model.digit_model_train import (
    build_data_loaders, build_model, get_training_device,
    seed_training, train_model,
)

from scripts.model.digit_model_runs import (
    allocate_run, iter_validation_paths, load_run, save_run_record, write_json, write_run_readme,
)
from scripts.project.sweep.digit_project_sweep_reports import save_comparison
from scripts.project.sweep.digit_project_fingerprints_and_protection import (
    capture_protected_files, order_fingerprint, state_fingerprint, verify_protected_files,
)

TARGET_RATES = (1e-6, 1e-5, 1e-4, 1e-3)
ACTIVATIONS = ("relu", "tanh")
MODEL_CHOICES = ("bespoke_upsampling", "bespoke")
DEFAULT_MODEL_NAME = "bespoke"
MODEL_NAME = DEFAULT_MODEL_NAME
SEED = 42
BATCH_SIZE = 64
EPOCHS = 3
VALIDATION_FRACTION = 0.2
WARMUP_FRACTION = 0.1
WEIGHT_DECAY = 0.0
ROTATION_DEGREES = 0.0
AUGMENTATION_SEED = 42
ROTATION_ANGLES = None
L2_STRENGTH = 0.0
DECOUPLED_WEIGHT_DECAY = 0.0

PROTECTED_FILE_GLOBS = (
    "data/models/*.pt",
    "data/validation_outputs/*.pt",
    "data/runs/*/*.pt",
)
PROTECTED_LENET_NOTEBOOK = "notebooks/02_lenet_style_cnn.ipynb"


def unique_run_id():
    """Make an ID for a new run folder.

    Use an Eastern Time timestamp down to the second and eight random
    hex characters to distinguish runs started in the same second.
    """
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]


def run_paths(run_id, root=PROJECT_ROOT, model_name="bespoke_upsampling"):
    """Use the existing model/validation pairing convention; refuse reused paths."""
    if model_name not in {"bespoke_upsampling", "bespoke"}:
        raise ValueError("Unsupported bespoke model name")
    return allocate_run(run_id, root)


class Tee:
    """Show progress and errors as they happen while saving them to a log."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams:
            stream.flush()


def synchronize(device):
    """Wait for queued GPU work to finish.

    Python can continue while the GPU is still working.

    Example 1:
    Sweep waits before starting a trial's timer. This makes sure any GPU
    work already queued has finished before the timed trial begins.

    Example 2:
    At the end of the trial, the sweep waits for the GPU to finish before
    stopping the timer. Otherwise, Python could stop the timer while the
    GPU is still working.
    """
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def run_new_trial(
    *, rate, activation, train, device, directory,
    expected_init, expected_order,
    dataset_hash, source_hashes, environment,
    summaries, runs, status,
):
    """Run and record one new configuration; return fingerprint expectations.

    summaries, runs and status are updated in place, as in execute_sweep.
    Completed-run skipping belongs to execute_sweep.
    """
    seed_training(SEED)
    train_loader, val_loader = build_data_loaders(train, VALIDATION_FRACTION, BATCH_SIZE, SEED,
                                                 ROTATION_DEGREES, AUGMENTATION_SEED, ROTATION_ANGLES)
    model_config = {"model_name": MODEL_NAME, "activation": activation}
    if MODEL_NAME == "bespoke_upsampling":
        model_config["upsample_mode"] = "bilinear"
    model = build_model(**model_config)
    initial_hash, order_hash = state_fingerprint(model), order_fingerprint(train_loader)
    expected_init = expected_init or initial_hash
    expected_order = expected_order or order_hash
    assert initial_hash == expected_init and order_hash == expected_order
    run_id = unique_run_id()
    checkpoint_path, validation_path = run_paths(run_id, root=PROJECT_ROOT, model_name=MODEL_NAME)
    total_steps = EPOCHS * len(train_loader)
    warmup_steps = math.ceil(WARMUP_FRACTION * total_steps)
    schedule = {"type": "linear_warmup_then_constant", "fraction": WARMUP_FRACTION,
                "total_optimizer_steps": total_steps, "warmup_steps": warmup_steps,
                "step_numbering": "one-based optimizer updates; no reset between epochs",
                "rate_at_step_zero": 0.0, "first_update_rate": next(linear_warmup_rate(rate, warmup_steps)),
                "target_rate": rate, "target_reached_at_step": warmup_steps, "decay": "none"}
    status["active_run"] = {"run_id": run_id, "activation": activation, "target_learning_rate": rate}
    write_json(directory / "status.json", status)
    print(f"\nSTART {run_id} | {activation} | target_lr={rate:g} | {EPOCHS} epochs | warmup={warmup_steps}/{total_steps} steps", flush=True)
    synchronize(device)
    run_start = time.perf_counter()
    run_directory = checkpoint_path.parent
    write_json(run_directory / "config.json", {
        "model_config": model_config, "seed": SEED, "validation_fraction": VALIDATION_FRACTION,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "learning_rate": rate,
        "schedule": schedule, "augmentation": rotation_configuration(ROTATION_DEGREES, AUGMENTATION_SEED, ROTATION_ANGLES),
        "regularization": regularization_configuration(L2_STRENGTH, DECOUPLED_WEIGHT_DECAY),
        "optimizer": "AdamW" if DECOUPLED_WEIGHT_DECAY else "Adam", "weight_decay": WEIGHT_DECAY})
    write_run_readme(run_directory, status="running")
    try:
        with (run_directory / "run.log").open("x") as run_log, redirect_stdout(Tee(sys.stdout, run_log)), redirect_stderr(Tee(sys.stderr, run_log)):
            model, history, best_epoch, logits, labels = train_model(
                model, train_loader, val_loader, torch.nn.CrossEntropyLoss(reduction="none"),
                EPOCHS, checkpoint_path, learning_rate=rate,
                warmup_fraction=WARMUP_FRACTION, weight_decay=WEIGHT_DECAY,
                l2_strength=L2_STRENGTH, decoupled_weight_decay=DECOUPLED_WEIGHT_DECAY,
            )
    except BaseException as error:
        with (run_directory / "run.log").open("a") as run_log:
            traceback.print_exception(error, file=run_log)
        write_run_readme(run_directory, status="interrupted_or_failed")
        raise
    synchronize(device)
    elapsed = time.perf_counter() - run_start
    val_images, val_labels = val_loader.dataset.tensors
    val_hash = hashlib.sha256(val_images.numpy().tobytes() + val_labels.numpy().tobytes()).hexdigest()
    artifact = {"run_id": run_id, "checkpoint_path": str(checkpoint_path), "logits": logits,
                "labels": labels, "best_epoch": best_epoch, "seed": SEED,
                "validation_fraction": VALIDATION_FRACTION, "model_config": model_config,
                "training_config": {"seed": SEED, "validation_fraction": VALIDATION_FRACTION,
                                    "batch_size": BATCH_SIZE, "learning_rate": rate, "epochs": EPOCHS,
                                    "optimizer": "AdamW" if DECOUPLED_WEIGHT_DECAY else "Adam", "weight_decay": WEIGHT_DECAY,
                                    "regularization": regularization_configuration(L2_STRENGTH, DECOUPLED_WEIGHT_DECAY),
                                    "checkpoint_selection": "lowest_validation_loss", "schedule": schedule,
                                    "augmentation": rotation_configuration(ROTATION_DEGREES, AUGMENTATION_SEED, ROTATION_ANGLES),
                                    "training_examples_per_epoch": len(train_loader.dataset),
                                    "optimizer_steps_per_epoch": len(train_loader),
                                    "validation_examples": len(val_loader.dataset)},
                "environment": environment, "dataset_sha256": dataset_hash, "validation_sha256": val_hash,
                "initial_weights_sha256": initial_hash, "first_epoch_order_sha256": order_hash,
                "source_sha256": source_hashes, "history": history, "elapsed_seconds": elapsed,
                "sweep_directory": str(directory), "execution_mode": "sequential"}
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    with validation_path.open("xb") as output:
        torch.save(artifact, output)
    save_run_record(run_directory, artifact, status="completed")
    best = history[best_epoch - 1]
    predictions = logits.argmax(1)
    matrix = torch.bincount(labels * 10 + predictions, minlength=100).reshape(10, 10).double()
    denominator = matrix.sum(0) + matrix.sum(1)
    f1 = torch.where(denominator > 0, 2 * matrix.diag() / denominator, 0).mean().item()
    summary = {"run_id": run_id, "activation": activation, "target_learning_rate": rate,
               "best_epoch": best_epoch, "val_loss": best["val_loss"], "val_accuracy": best["val_accuracy"],
               "macro_f1": f1, "elapsed_seconds": elapsed, "checkpoint_path": str(checkpoint_path),
               "validation_outputs": str(validation_path)}
    summaries.append(summary)
    runs.append(artifact)
    status["completed_runs"] = summaries
    write_json(directory / "status.json", status)
    save_comparison(
        directory, summaries, runs, target_rates=TARGET_RATES,
        epochs=EPOCHS, warmup_fraction=WARMUP_FRACTION,
    )
    print(f"DONE {run_id} | best_epoch={best_epoch} | val_accuracy={best['val_accuracy']:.6%} | {elapsed:.1f}s", flush=True)
    del model, train_loader, val_loader
    torch.mps.empty_cache()
    return expected_init, expected_order


def execute_sweep(directory, resume=False):
    device = get_training_device()
    if device.type != "mps":
        raise RuntimeError(f"Expected authorized Mac Studio MPS device; got {device}")
    train = pd.read_csv(PROJECT_ROOT / "data/raw/train.csv")
    dataset_hash = hashlib.sha256(train[["label", *PIXEL_COLUMNS]].to_numpy().tobytes()).hexdigest()
    protected_hashes = capture_protected_files(
        PROJECT_ROOT,
        PROTECTED_FILE_GLOBS,
        additional_file_paths=(PROJECT_ROOT / PROTECTED_LENET_NOTEBOOK,),
    )
    source_paths = [Path(__file__),
                    Path(__file__).with_name("digit_project_sweep_cli.py"),
                    Path(__file__).with_name("digit_project_sweep_reports.py"),
                    Path(__file__).with_name("digit_project_fingerprints_and_protection.py"),
                    PROJECT_ROOT / "scripts/model/digit_model_train.py",
                    PROJECT_ROOT / "scripts/model/digit_model_definitions.py",
                    PROJECT_ROOT / "scripts/model/digit_model_metrics.py",
                    PROJECT_ROOT / "scripts/model/digit_model_runs.py"]
    source_hashes = {str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    environment = {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
                   "pandas": pd.__version__, "sklearn": sklearn.__version__, "device": str(device)}
    status = {"status": "running", "mode": "sequential", "architecture": ("unchanged 224-upsample eight-stage bespoke" if MODEL_NAME == "bespoke_upsampling" else "28-input five-stage BespokeCNN"),
              "model_name": MODEL_NAME, "regularization": regularization_configuration(L2_STRENGTH, DECOUPLED_WEIGHT_DECAY), "augmentation": rotation_configuration(ROTATION_DEGREES, AUGMENTATION_SEED, ROTATION_ANGLES),
              "target_rates": TARGET_RATES, "activations": ACTIVATIONS, "epochs_per_run": EPOCHS,
              "warmup_fraction": WARMUP_FRACTION, "weight_decay": WEIGHT_DECAY,
              "source_sha256": source_hashes, "environment": environment, "completed_runs": []}
    summaries, runs = [], []
    if resume:
        prior = json.loads((directory / "status.json").read_text())
        status["resume_events"] = prior.get("resume_events", []) + [{
            "utc": datetime.now(ZoneInfo("UTC")).isoformat(),
            "previous_active_run": prior.get("active_run"),
            "reason": "Previous runner absent after tool transport disconnect; incomplete run restarts with fresh ID",
        }]
        # Recover completed artifacts even if the process ended before updating status.
        for path in iter_validation_paths(PROJECT_ROOT):
            saved = load_run(path)
            if saved.get("sweep_directory") != str(directory):
                continue
            if len(saved["history"]) != EPOCHS or not Path(saved["checkpoint_path"]).is_file():
                raise RuntimeError(f"Incomplete saved artifact requires inspection: {path}")
            if saved["model_config"]["model_name"] != MODEL_NAME:
                raise RuntimeError("Saved model differs; choose a new experiment directory")
            config = saved["training_config"]
            expected = {"seed": SEED, "validation_fraction": VALIDATION_FRACTION,
                        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "optimizer": "AdamW" if DECOUPLED_WEIGHT_DECAY else "Adam",
                        "weight_decay": WEIGHT_DECAY}
            if any(config.get(key) != value for key, value in expected.items()):
                raise RuntimeError("Resume configuration differs from saved runs; choose a new sweep directory")
            if config.get("regularization", regularization_configuration()) != regularization_configuration(L2_STRENGTH, DECOUPLED_WEIGHT_DECAY):
                raise RuntimeError("Resume regularization differs; choose a new experiment directory")
            if config.get("augmentation", rotation_configuration()) != rotation_configuration(ROTATION_DEGREES, AUGMENTATION_SEED, ROTATION_ANGLES):
                raise RuntimeError("Resume augmentation differs; choose a new experiment directory")
            if config["schedule"]["fraction"] != WARMUP_FRACTION:
                raise RuntimeError("Resume warmup differs from saved runs; choose a new sweep directory")
            if config["learning_rate"] not in TARGET_RATES or saved["model_config"]["activation"] not in ACTIVATIONS:
                raise RuntimeError("Resume search space differs from saved runs; choose a new sweep directory")
            best = saved["history"][saved["best_epoch"] - 1]
            predictions = saved["logits"].argmax(1)
            matrix = torch.bincount(saved["labels"] * 10 + predictions, minlength=100).reshape(10, 10).double()
            denominator = matrix.sum(0) + matrix.sum(1)
            f1 = torch.where(denominator > 0, 2 * matrix.diag() / denominator, 0).mean().item()
            summaries.append({"run_id": saved["run_id"], "activation": saved["model_config"]["activation"],
                              "target_learning_rate": saved["training_config"]["learning_rate"],
                              "best_epoch": saved["best_epoch"], "val_loss": best["val_loss"],
                              "val_accuracy": best["val_accuracy"], "macro_f1": f1,
                              "elapsed_seconds": saved["elapsed_seconds"], "checkpoint_path": saved["checkpoint_path"],
                              "validation_outputs": str(path)})
            runs.append(saved)
        keys = [(row["target_learning_rate"], row["activation"]) for row in summaries]
        if len(set(keys)) != len(keys):
            raise RuntimeError("Duplicate completed configurations; refusing automatic resume")
        status["completed_runs"] = summaries
    expected_init = runs[0]["initial_weights_sha256"] if runs else None
    expected_order = runs[0]["first_epoch_order_sha256"] if runs else None
    sweep_start = time.perf_counter()
    for rate in TARGET_RATES:
        for activation in ACTIVATIONS:
            completed = next((row for row in summaries if row["activation"] == activation
                              and row["target_learning_rate"] == rate), None)
            if completed is not None:
                print(f"Already completed, no retraining | {activation} | target_lr={rate:g} | "
                      f"validation_accuracy={completed['val_accuracy']:.2%}", flush=True)
                continue
            expected_init, expected_order = run_new_trial(
                rate=rate, activation=activation, train=train, device=device,
                directory=directory,
                expected_init=expected_init, expected_order=expected_order,
                dataset_hash=dataset_hash, source_hashes=source_hashes,
                environment=environment, summaries=summaries, runs=runs,
                status=status,
            )
    verify_protected_files(protected_hashes)
    status.update(status="completed", elapsed_seconds=time.perf_counter() - sweep_start,
                  protected_files_verified=len(protected_hashes))
    status.pop("active_run", None)
    write_json(directory / "status.json", status)
    print(f"\nSWEEP COMPLETE: {len(summaries)} runs; protected files verified; {directory}", flush=True)


def active_sweep_directories():
    """Read managed-run locks without starting or interrupting any work."""
    active = []
    for lock_path in (PROJECT_ROOT / "data/runs/experiments").glob("bespoke_lr_sweep_*/.sweep.lock"):
        try:
            with exclusive_sweep_lock(lock_path):
                pass
        except BlockingIOError:
            active.append(lock_path.parent)
        except FileNotFoundError:
            # The sweep directory may have been removed during the scan.
            continue
    return active


class SweepCommandError(ValueError):
    """The requested new or resumed sweep cannot be started."""


def run_managed_sweep(
    *, model_name, resume_directory, epochs, learning_rates, warmup_fraction,
    weight_decay, activations, rotation_degrees, augmentation_seed, rotation_angles,
    l2_strength, decoupled_weight_decay,
):
    """Set up, lock, log, and execute a fresh or resumed sweep."""
    global EPOCHS, TARGET_RATES, WARMUP_FRACTION, WEIGHT_DECAY, MODEL_NAME
    global ACTIVATIONS, ROTATION_DEGREES, AUGMENTATION_SEED, ROTATION_ANGLES
    global L2_STRENGTH, DECOUPLED_WEIGHT_DECAY

    experiments = PROJECT_ROOT / "data/runs/experiments"
    experiments.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        try:
            locks.enter_context(exclusive_sweep_lock(experiments / ".managed-sweep.lock", record_pid=True))
        except BlockingIOError as error:
            raise SweepCommandError("A managed sweep is already running; no duplicate training started.") from error
        EPOCHS, TARGET_RATES = epochs, tuple(learning_rates)
        WARMUP_FRACTION, WEIGHT_DECAY = warmup_fraction, weight_decay
        ACTIVATIONS = tuple(activations)
        ROTATION_DEGREES, AUGMENTATION_SEED = rotation_degrees, augmentation_seed
        ROTATION_ANGLES = tuple(rotation_angles) if rotation_angles is not None else None
        L2_STRENGTH, DECOUPLED_WEIGHT_DECAY = l2_strength, decoupled_weight_decay
        return _run_locked_sweep(model_name, resume_directory, experiments)


def _run_locked_sweep(model_name, resume_directory, experiments):
    """Validate and run while the caller holds the project-wide lock."""
    global MODEL_NAME

    active = active_sweep_directories()
    if active:
        raise SweepCommandError("A managed sweep is already running; no duplicate training started: " + str(active[0]))
    if resume_directory:
        directory = resume_directory.resolve()
        if directory.parent != experiments.resolve():
            raise ValueError("Resume directory must be an existing project experiment")
        if not (directory / "status.json").is_file():
            raise ValueError("Resume status file not found")
        prior_status = json.loads((directory / "status.json").read_text())
        if prior_status.get("regularization", regularization_configuration()) != regularization_configuration(L2_STRENGTH, DECOUPLED_WEIGHT_DECAY):
            raise SweepCommandError("Saved experiment uses different regularization; choose a new results directory")
        if prior_status.get("augmentation", rotation_configuration()) != rotation_configuration(ROTATION_DEGREES, AUGMENTATION_SEED, ROTATION_ANGLES):
            raise SweepCommandError("Saved experiment uses different augmentation; choose a new results directory")
        prior_model = prior_status.get("model_name", "bespoke_upsampling")
        if prior_model not in MODEL_CHOICES:
            raise SweepCommandError("Saved experiment uses an unsupported model")
        if model_name is not None and model_name != prior_model:
            raise SweepCommandError("Saved experiment uses a different model; choose a new results directory")
        MODEL_NAME = prior_model
    else:
        MODEL_NAME = model_name or DEFAULT_MODEL_NAME
        directory = experiments / f"bespoke_lr_sweep_{unique_run_id()}"
        directory.mkdir(parents=True, exist_ok=False)
    with exclusive_sweep_lock(directory / ".sweep.lock", record_pid=True):
        with (directory / "sweep.log").open("a" if resume_directory else "x", buffering=1) as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                print(f"Learning-rate testing results: {directory}", flush=True)
                try:
                    execute_sweep(directory, resume=bool(resume_directory))
                except BaseException as error:
                    status_path = directory / "status.json"
                    status = json.loads(status_path.read_text()) if status_path.exists() else {}
                    status.update(status="failed", error=f"{type(error).__name__}: {error}")
                    write_json(status_path, status)
                    raise
