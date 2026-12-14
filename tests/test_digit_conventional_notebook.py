"""Prepared conventional-notebook controls and isolation; no training."""
from pathlib import Path
from tempfile import TemporaryDirectory
import contextlib
import io
import json
import sys
import unittest
from unittest.mock import patch
from scripts.project.sweep import digit_project_sweep_launcher as experiments
from scripts.project.sweep import digit_project_lr_activation_sweep as sweep
from scripts.project.sweep import digit_project_sweep_cli as cli


class ConventionalNotebookTests(unittest.TestCase):
    def test_conventional_model_forwarded_without_training(self):
        class FakeProcess:
            stdout=['Learning-rate testing results: /tmp/conventional-test\n']
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def wait(self):return 0
        with patch.object(sweep,'active_sweep_directories',return_value=[]),patch('subprocess.Popen',return_value=FakeProcess()) as launch:
            experiments.run_training_sweep(epochs=3,learning_rates=(1e-6,1e-5,1e-4,1e-3),warmup_fraction=.1,weight_decay=0,model_name='bespoke')
        command=launch.call_args.args[0]
        self.assertEqual(command[command.index('--model')+1],'bespoke')
        self.assertNotIn('--resume-directory',command)

    def test_run_id_is_unique_across_models(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            old=sweep.run_paths('first_id',root,model_name='bespoke_upsampling')
            new=sweep.run_paths('second_id',root,model_name='bespoke')
            self.assertNotEqual(old[0].parent,new[0].parent)
            self.assertEqual(new[0].name,'checkpoint.pt')
            self.assertEqual(new[1].parent,new[0].parent)
            with self.assertRaises(FileExistsError):
                sweep.run_paths('first_id',root,model_name='bespoke')

    def test_cli_selects_native_model_by_default_and_allows_explicit_upsampling(self):
        with TemporaryDirectory() as folder, patch.object(sweep, 'PROJECT_ROOT', Path(folder)), \
                patch.object(sweep, 'MODEL_NAME', sweep.MODEL_NAME), \
                patch.object(sweep, 'execute_sweep', side_effect=lambda *args, **kwargs: seen.append(sweep.MODEL_NAME)):
            seen = []
            for options in ([], ['--model', 'bespoke_upsampling']):
                with patch.object(sys, 'argv', ['test', '--run', *options]), contextlib.redirect_stdout(io.StringIO()):
                    cli.main()
            self.assertEqual(seen, ['bespoke', 'bespoke_upsampling'])

    def test_cli_resume_infers_saved_model_with_legacy_fallback(self):
        with TemporaryDirectory() as folder, patch.object(sweep, 'PROJECT_ROOT', Path(folder)), \
                patch.object(sweep, 'MODEL_NAME', sweep.MODEL_NAME), \
                patch.object(sweep, 'execute_sweep', side_effect=lambda directory, resume: seen.append((sweep.MODEL_NAME, resume))):
            seen = []
            for name, metadata in [('modern', {'model_name': 'bespoke'}), ('legacy', {})]:
                directory = Path(folder) / 'data/runs/experiments' / name
                directory.mkdir(parents=True)
                (directory / 'status.json').write_text(json.dumps(metadata))
                with patch.object(sys, 'argv', ['test', '--run', '--resume-directory', str(directory)]), contextlib.redirect_stdout(io.StringIO()):
                    cli.main()
            self.assertEqual(seen, [('bespoke', True), ('bespoke_upsampling', True)])

    def test_cross_model_resume_rejected_before_mutating_old_group(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);directory=root/'data/runs/experiments/old';directory.mkdir(parents=True)
            status=directory/'status.json';status.write_text(json.dumps({'model_name':'bespoke_upsampling','status':'completed'}));before=status.read_bytes()
            with patch.object(sweep,'PROJECT_ROOT',root),patch.object(sweep,'MODEL_NAME','bespoke_upsampling'),patch.object(sweep,'active_sweep_directories',return_value=[]),patch.object(sweep,'execute_sweep',side_effect=AssertionError('No training')) as train,patch.object(sys,'argv',['test','--run','--model','bespoke','--resume-directory',str(directory)]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):cli.main()
                train.assert_not_called()
            self.assertEqual(status.read_bytes(),before)
            self.assertFalse((directory/'sweep.log').exists())


if __name__=='__main__':unittest.main()
