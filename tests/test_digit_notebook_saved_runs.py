import json
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import hashlib
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from scripts.dataset.digit_dataset_augmentation import rotation_configuration
from scripts.dataset.digit_dataset_config import PIXEL_COLUMNS
from scripts.model.digit_model_training_options import regularization_configuration
from scripts.project.analysis import investigate_saved_errors
from scripts.project.sweep import digit_project_upsampling_reuse as sweep_reuse


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_03 = "03_bespoke_upsampling_cnn.ipynb"
NOTEBOOK_05 = "05_bespoke_conventional_cnn_performance.ipynb"


def notebook_cell(filename, marker):
    notebook = json.loads((ROOT / "notebooks" / filename).read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    matches = [source for source in sources if marker in source]
    if len(matches) != 1:
        raise AssertionError(f"Expected one cell containing {marker!r} in {filename}")
    return compile(matches[0], filename, "exec")


class NotebookSavedRunsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.experiments = self.root / "data" / "runs" / "experiments"
        self.experiments.mkdir(parents=True)

    def sweep_cells(self):
        launch = Mock(return_value=self.experiments / "new")
        env = dict(Path=Path, project_root=self.root, sweep_reuse=sweep_reuse,
                   sweep_launcher=SimpleNamespace(run_training_sweep=launch))
        exec(notebook_cell(NOTEBOOK_03, "FORCE_FRESH_RUN = False"), env)
        cell = notebook_cell(NOTEBOOK_03, "sweep_reuse.select_sweep(")
        return cell, env, launch

    def test_empty_auto_starts_fresh_but_missing_explicit_resume_stops(self):
        cell, env, launch = self.sweep_cells()
        exec(cell, env)
        launch.assert_called_once()
        self.assertIsNone(launch.call_args.kwargs["sweep_directory"])
        self.assertEqual(launch.call_args.kwargs["model_name"], "bespoke_upsampling")
        self.assertEqual(env["SWEEP_DIRECTORY"], launch.return_value)

        launch.reset_mock()
        missing = self.experiments / "missing"
        env["RESUME_SWEEP_DIRECTORY"] = missing
        with redirect_stdout(StringIO()) as out:
            exec(cell, env)
            exec(cell, env)
        self.assertIn("status.json", out.getvalue())
        self.assertEqual(env["RESUME_SWEEP_DIRECTORY"], missing)
        self.assertIsNone(env["SWEEP_DIRECTORY"])
        launch.assert_not_called()

    def test_matching_completed_sweep_reuses_unless_force_fresh(self):
        cell, env, launch = self.sweep_cells()
        saved = self.experiments / "completed"
        saved.mkdir()
        csv_path = self.root / "data" / "raw" / "train.csv"
        csv_path.parent.mkdir()
        columns = ["label", *PIXEL_COLUMNS]
        frame = pd.DataFrame([[0] * len(columns)], columns=columns)
        frame.to_csv(csv_path, index=False)
        fingerprint = hashlib.sha256(frame.to_numpy().tobytes()).hexdigest()
        checkpoint = self.root / "checkpoint.pt"
        checkpoint.write_bytes(b"synthetic checkpoint")
        augmentation = rotation_configuration()
        regularization = regularization_configuration()
        status = dict(status="completed", model_name="bespoke_upsampling",
                      epochs_per_run=env["EPOCHS"], target_rates=env["LEARNING_RATES"],
                      activations=env["ACTIVATIONS"], warmup_fraction=env["WARMUP_FRACTION"],
                      weight_decay=env["WEIGHT_DECAY"], augmentation=augmentation,
                      regularization=regularization, completed_runs=[])
        records = {}
        for rate in env["LEARNING_RATES"]:
            for activation in env["ACTIVATIONS"]:
                output = str(self.root / f"{activation}-{rate}.pt")
                status["completed_runs"].append(
                    dict(target_learning_rate=rate, activation=activation, validation_outputs=output)
                )
                records[output] = dict(
                    sweep_directory=str(saved), checkpoint_path=str(checkpoint), dataset_sha256=fingerprint,
                    history=[{}] * env["EPOCHS"],
                    model_config=dict(model_name="bespoke_upsampling", activation=activation,
                                      upsample_mode=env["UPSAMPLE_MODE"]),
                    training_config=dict(epochs=env["EPOCHS"], seed=env["SEED"],
                                         validation_fraction=env["VALIDATION_FRACTION"], batch_size=env["BATCH_SIZE"],
                                         learning_rate=rate, optimizer="Adam", weight_decay=env["WEIGHT_DECAY"],
                                         augmentation=augmentation, regularization=regularization,
                                         checkpoint_selection="lowest_validation_loss",
                                         schedule={"fraction": env["WARMUP_FRACTION"]}),
                )
        (saved / "status.json").write_text(json.dumps(status), encoding="utf-8")

        with patch.object(sweep_reuse, "load_run", side_effect=lambda path, **_: records[path]) as load:
            with redirect_stdout(StringIO()):
                exec(cell, env)
            self.assertEqual(env["SWEEP_DIRECTORY"], saved)
            self.assertEqual(load.call_count, len(records))
            launch.assert_not_called()

            load.reset_mock()
            env["FORCE_FRESH_RUN"] = True
            exec(cell, env)
            exec(cell, env)
            self.assertEqual(launch.call_count, 2)
            self.assertTrue(all(call.kwargs["sweep_directory"] is None for call in launch.call_args_list))
            load.assert_not_called()

    def test_gallery_skips_missing_winner_files_without_using_runner_up(self):
        cell = notebook_cell(NOTEBOOK_05, "# test-id: digit-recognizer-notebook-05-saved-error-gallery")
        winner = self.root / "winner.pt"
        runner_up = self.root / "runner-up.pt"
        runner_up.touch()
        rows = [
            {"val_loss": 0.2, "validation_outputs": str(runner_up)},
            {"val_loss": 0.1, "validation_outputs": str(winner)},
        ]
        for missing, expected_loads in (("predictions", 0), ("checkpoint", 1)):
            with self.subTest(missing=missing):
                if missing == "checkpoint":
                    winner.touch()
                env = dict(project_root=self.root, SELECTED_RUNS=rows, ERROR_REPORT_DIRECTORY=runner_up)
                with patch("scripts.model.digit_model_runs.load_run",
                           return_value={"checkpoint_path": str(self.root / "missing.pt")}) as load:
                    with redirect_stdout(StringIO()) as out:
                        exec(cell, env)
                self.assertIsNone(env["ERROR_REPORT_DIRECTORY"])
                self.assertIn(missing, out.getvalue())
                self.assertEqual(load.call_count, expected_loads)
                if expected_loads:
                    load.assert_called_once_with(winner.resolve())

    def test_failed_comparison_clears_the_old_gallery_winner(self):
        config = notebook_cell(NOTEBOOK_05, "FRESH_RUNS = False")
        compare = notebook_cell(NOTEBOOK_05, "SELECTED_RUNS = augmented_comparison.run_augmented_comparison(")
        gallery = notebook_cell(NOTEBOOK_05, "# test-id: digit-recognizer-notebook-05-saved-error-gallery")
        for settings, expected_error in (({}, RuntimeError), ({"MODEL_NAME": "different"}, AssertionError),
                                         ({"SEED": 0}, AssertionError), ({"ROTATION_FILL": 1}, AssertionError),
                                         ({"WEIGHT_DECAY": 1}, AssertionError)):
            with self.subTest(settings=settings):
                run = Mock(side_effect=RuntimeError("comparison failed"))
                env = dict(project_root=self.root, augmented_comparison=SimpleNamespace(run_augmented_comparison=run))
                exec(config, env)
                old = self.root / "old.pt"
                old.touch()
                env.update(settings, SELECTED_RUNS=[{"val_loss": 0.1, "validation_outputs": str(old)}])
                with self.assertRaises(expected_error):
                    exec(compare, env)
                self.assertEqual(env["SELECTED_RUNS"], [])
                with patch.object(investigate_saved_errors, "investigate_saved_errors") as report:
                    with redirect_stdout(StringIO()) as out:
                        exec(gallery, env)
                    report.assert_not_called()
                self.assertIn("Run the three-epoch comparison", out.getvalue())
                self.assertIsNone(env["ERROR_REPORT_DIRECTORY"])


if __name__ == "__main__":
    unittest.main()
