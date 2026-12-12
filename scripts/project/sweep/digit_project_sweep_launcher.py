"""Launch the shared sweep and stream progress back to its caller."""
from pathlib import Path
import signal
import subprocess
import sys

from scripts.dataset.digit_dataset_config import PROJECT_ROOT


def run_training_sweep(
    *,
    epochs,
    learning_rates,
    warmup_fraction,
    weight_decay,
    sweep_directory=None,
    model_name="bespoke",
    activations=None,
    rotation_degrees=None,
    augmentation_seed=42,
    rotation_angles=None,
    l2_strength=0.0,
    decoupled_weight_decay=0.0,
):
    """Compare learning rates and relu/tanh activations for a chosen model.

    Takes model and training settings, optional augmentation and regularization
    settings, and an optional directory to resume. Runs each learning-rate and
    activation combination one at a time using the sweep utility.

    Prints progress as training runs, saves results through the utility, and
    returns the sweep directory when finished.

    epochs:
        Number of training epochs for each configuration.

    learning_rates:
        Target learning rates to test with each selected activation.

    warmup_fraction:
        Fraction of each run's total optimizer steps used to increase the
        learning rate to its target. Use 0 for no warm-up.

    weight_decay:
        Legacy optimizer weight-decay setting. This sweep utility requires 0;
        use decoupled_weight_decay to test AdamW weight decay.

    sweep_directory:
        Existing sweep directory to resume. Defaults to None, which creates
        a new directory.

    model_name:
        Model to train: "bespoke" or "bespoke_upsampling".
        Defaults to "bespoke", the conventional model.

    activations:
        Activation names to test: "relu", "tanh", or both.
        Defaults to None, which uses the utility's default of both.

    rotation_degrees:
        Maximum random rotation in either direction, in degrees.
        Defaults to None, which leaves random rotation disabled.

    augmentation_seed:
        Seed for reproducible rotation augmentation. Defaults to 42.

    rotation_angles:
        Fixed rotation angles to use instead of random rotations.
        Defaults to None. Do not combine with nonzero rotation_degrees.

    l2_strength:
        Strength of the explicit L2 penalty on eligible model weights.
        Defaults to 0.0, which disables the penalty.

    decoupled_weight_decay:
        AdamW weight-decay strength for eligible model weights.
        Defaults to 0.0, which uses Adam without decoupled weight decay.

    Returns:
        Path to the sweep directory, or None if no directory was supplied
        and the utility did not report one.
    """
    from scripts.project.sweep.digit_project_lr_activation_sweep import active_sweep_directories

    active = active_sweep_directories()
    if active:
        raise RuntimeError(f"A sweep is already running at {active[0]}; no duplicate training started.")
    command = [sys.executable, "-u", str(PROJECT_ROOT / "scripts/project/sweep/digit_project_sweep_cli.py"),
               "--run", "--epochs", str(epochs), "--learning-rates", *map(str, learning_rates),
               "--warmup-fraction", str(warmup_fraction), "--weight-decay", str(weight_decay),
               "--model", model_name]
    if activations is not None:
        command.extend(["--activations", *activations])
    if rotation_degrees is not None:
        command.extend(["--rotation-degrees", str(rotation_degrees), "--augmentation-seed", str(augmentation_seed)])
    if rotation_angles is not None:
        command.extend(["--rotation-angles", *map(str, rotation_angles), "--augmentation-seed", str(augmentation_seed)])
    if l2_strength or decoupled_weight_decay:
        command.extend(["--l2-strength", str(l2_strength), "--decoupled-weight-decay", str(decoupled_weight_decay)])
    selected = Path(sweep_directory) if sweep_directory is not None else None
    if selected is not None:
        command.extend(["--resume-directory", str(selected)])
    with subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                for prefix in ("Learning-rate testing results: ", "SWEEP_DIRECTORY "):
                    if line.startswith(prefix):
                        selected = Path(line.removeprefix(prefix).strip())
                        break
        except KeyboardInterrupt:
            process.send_signal(signal.SIGINT)
            process.wait()
            raise
        if process.wait() != 0:
            raise RuntimeError("Sweep stopped; inspect its preserved log/status before restarting.")
    return selected
