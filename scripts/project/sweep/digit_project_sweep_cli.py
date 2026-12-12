"""Run a grid search to test performance over different combinations of
learning rates and activation functions.

--help  Show the available options.
--run   Start training.

Learning rate (e.g., 1e-4 or 1e-3).
Activation (tanh or ReLU; pass tanh or relu).
Model (default: bespoke, which uses 28×28 digit images directly).

Default grid:
- Four learning rates.
- Two activation functions.
- Eight combinations, run one at a time for three epochs each.
- The same stratified 80/20 train/validation split for every combination.

Sweep logs and comparisons are saved under data/runs/experiments.
Individual runs are saved under data/runs. Use --resume-directory
with --run to reuse completed configurations and restart incomplete ones."""
import argparse
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.model.digit_model_training_options import regularization_configuration
from scripts.project.sweep import digit_project_lr_activation_sweep as sweep


def build_sweep_parser():
    """Define the command-line options for the sweep."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--run", action="store_true", help="Execute all eight authorized serial runs")
    parser.add_argument("--resume-directory", type=Path, help="Recover completed runs and restart incomplete configurations with new IDs")
    parser.add_argument("--model", choices=sweep.MODEL_CHOICES,
                        help=f"Model for a new sweep (default: {sweep.DEFAULT_MODEL_NAME}); on resume, defaults to the saved model.")
    parser.add_argument("--epochs", type=int, default=sweep.EPOCHS)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=sweep.TARGET_RATES)
    parser.add_argument("--warmup-fraction", type=float, default=sweep.WARMUP_FRACTION)
    parser.add_argument("--weight-decay", type=float, default=sweep.WEIGHT_DECAY)
    parser.add_argument("--activations", nargs="+", choices=("relu", "tanh"), default=sweep.ACTIVATIONS)
    parser.add_argument("--rotation-degrees", type=float, default=0.0)
    parser.add_argument("--augmentation-seed", type=int, default=42)
    parser.add_argument("--rotation-angles", type=float, nargs="+", default=None)
    parser.add_argument("--l2-strength", type=float, default=0.0)
    parser.add_argument("--decoupled-weight-decay", type=float, default=0.0)
    return parser


def validate_sweep_args(args, parser):
    """Report invalid flag combinations before starting the sweep."""
    if args.epochs < 1 or any(not math.isfinite(rate) or rate <= 0 for rate in args.learning_rates):
        parser.error("Epochs and learning rates must be positive")
    if not 0 <= args.warmup_fraction <= 1 or args.weight_decay != 0:
        parser.error("Warmup must be between 0 and 1; this experiment requires zero weight decay")
    if not math.isfinite(args.rotation_degrees) or not 0 <= args.rotation_degrees <= 180:
        parser.error("Rotation degrees must be finite and between 0 and 180")
    if args.rotation_angles is not None:
        if args.rotation_degrees or not args.rotation_angles or len(set(args.rotation_angles)) != len(args.rotation_angles) or any(not math.isfinite(a) or abs(a) > 180 for a in args.rotation_angles):
            parser.error("Fixed angles must be unique finite degrees within [-180, 180], without random rotation")
    try:
        regularization_configuration(args.l2_strength, args.decoupled_weight_decay)
    except ValueError as error:
        parser.error(str(error))


def main():
    """Parse command-line arguments and dispatch the sweep."""
    parser = build_sweep_parser()
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return
    validate_sweep_args(args, parser)
    try:
        sweep.run_managed_sweep(
            model_name=args.model,
            resume_directory=args.resume_directory,
            epochs=args.epochs,
            learning_rates=args.learning_rates,
            warmup_fraction=args.warmup_fraction,
            weight_decay=args.weight_decay,
            activations=args.activations,
            rotation_degrees=args.rotation_degrees,
            augmentation_seed=args.augmentation_seed,
            rotation_angles=args.rotation_angles,
            l2_strength=args.l2_strength,
            decoupled_weight_decay=args.decoupled_weight_decay,
        )
    except sweep.SweepCommandError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
