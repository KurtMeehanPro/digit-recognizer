"""Verify notebook delegation and legacy imports without launching training."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from scripts.project import digit_project_notebook_helpers as project_experiments
from scripts.project.sweep import digit_project_sweep_launcher as sweep_launcher
from scripts.model import digit_model_train as helpers
from scripts.model import digit_model_definitions as definitions


class NotebookDelegationTests(unittest.TestCase):
    def test_inspection_defaults_to_conventional_model(self):
        with patch.object(project_experiments.models, 'build_model', return_value=lambda image: image) as build, patch('builtins.print'):
            project_experiments.check_model_expected_output()
        build.assert_called_once_with('bespoke', activation='relu')

    def test_inspection_preserves_explicit_upsampling_options(self):
        with patch.object(project_experiments.models, 'build_model', return_value=lambda image: image) as build, patch('builtins.print'):
            project_experiments.check_model_expected_output('tanh', 'nearest', 42, model_name='bespoke_upsampling')
        build.assert_called_once_with('bespoke_upsampling', activation='tanh', upsample_mode='nearest')

    def test_training_controls_are_forwarded_to_existing_runner(self):
        directory = Path('/tmp/controlled-sweep-test')
        class FakeProcess:
            stdout = [f'Learning-rate testing results: {directory}\n']
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def wait(self): return 0
        with patch('scripts.project.sweep.digit_project_lr_activation_sweep.active_sweep_directories', return_value=[]), patch('subprocess.Popen', return_value=FakeProcess()) as launch:
            selected = sweep_launcher.run_training_sweep(epochs=3, learning_rates=(1e-6,1e-5,1e-4,1e-3), warmup_fraction=.1, weight_decay=0, sweep_directory=directory)
        command=launch.call_args.args[0]
        self.assertEqual(command[0],sys.executable)
        self.assertEqual(Path(command[2]).relative_to(sweep_launcher.PROJECT_ROOT).as_posix(),
                         'scripts/project/sweep/digit_project_sweep_cli.py')
        self.assertEqual(command[command.index('--model')+1], 'bespoke')
        for flag, expected in [('--epochs','3'),('--warmup-fraction','0.1'),('--weight-decay','0')]:
            self.assertEqual(command[command.index(flag)+1],expected)
        start=command.index('--learning-rates')+1
        self.assertEqual(command[start:start+4],['1e-06','1e-05','0.0001','0.001'])
        self.assertEqual(selected,directory)

    def test_sweep_preserves_explicit_upsampling_model(self):
        class FakeProcess:
            stdout = []
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def wait(self): return 0
        with patch('scripts.project.sweep.digit_project_lr_activation_sweep.active_sweep_directories', return_value=[]), patch('subprocess.Popen', return_value=FakeProcess()) as launch:
            sweep_launcher.run_training_sweep(
                epochs=3, learning_rates=(1e-3,), warmup_fraction=.1,
                weight_decay=0, model_name='bespoke_upsampling',
            )
        command = launch.call_args.args[0]
        self.assertEqual(command[command.index('--model')+1], 'bespoke_upsampling')

    def test_running_sweep_blocks_notebook_launch(self):
        with patch('scripts.project.sweep.digit_project_lr_activation_sweep.active_sweep_directories', return_value=[Path('/tmp/active')]), patch('subprocess.Popen') as launch:
            with self.assertRaisesRegex(RuntimeError,'no duplicate'):
                sweep_launcher.run_training_sweep(epochs=3, learning_rates=(1e-6,), warmup_fraction=.1, weight_decay=0)
            launch.assert_not_called()

    def test_refresh_keeps_metric_compatibility_import_current(self):
        from scripts.model import digit_model_metrics as metrics
        project_experiments.refresh_helpers()
        self.assertIs(helpers.build_epoch_metrics, metrics.build_epoch_metrics)

    def test_legacy_helper_exports_remain_compatible(self):
        self.assertIs(helpers.LeNet,definitions.LeNet)
        self.assertIs(helpers.BespokeCNN_upsampling,definitions.BespokeCNN_upsampling)
        self.assertIsInstance(helpers.build_model('lenet'),definitions.LeNet)
        self.assertIsInstance(helpers.build_model('bespoke_upsampling'),definitions.BespokeCNN_upsampling)


if __name__ == '__main__': unittest.main()
