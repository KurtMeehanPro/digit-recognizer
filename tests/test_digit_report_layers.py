"""General and project reports share saved outputs without starting inference."""
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.model import digit_model_experiments as model_reports
from scripts.project import digit_project_notebook_helpers as project_reports
from scripts.project.experiments import digit_project_augmented_comparison as augmented_comparison


class ReportLayerTests(unittest.TestCase):
    def make_run(self):
        return {
            'run_id': 'saved-test',
            'model_config': {'activation': 'relu'},
            'training_config': {'learning_rate': .00075},
            'best_epoch': 1,
            'history': [
                {'epoch': 1, 'val_accuracy': .5, 'val_loss': .2},
                {'epoch': 2, 'val_accuracy': 1., 'val_loss': .3},
            ],
            'labels': torch.tensor([3, 5]),
            'logits': torch.tensor([[0., 0., 0., 1., 2., 0., 0., 0., 0., 0.],
                                    [0., 0., 0., 0., 0., 2., 0., 0., 0., 0.]]),
        }

    def test_model_report_has_no_project_dependency_or_digit_displays(self):
        source = Path(model_reports.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertFalse((node.module or '').startswith('scripts.project'))
            elif isinstance(node, ast.Import):
                self.assertFalse(any(a.name.startswith('scripts.project') for a in node.names))
        self.assertNotIn('plot_misclassified_digit', source)
        self.assertNotIn('inspect_last_validation_prediction', source)
        run = self.make_run()
        with patch.object(model_reports, 'display'), \
             patch.object(model_reports.models, 'plot_training_history', return_value=None), \
             patch.object(model_reports.metrics, 'plot_misclassified_digit', side_effect=AssertionError('Project display')), \
             patch.object(model_reports.models, 'inspect_last_validation_prediction', side_effect=AssertionError('Project display')), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            model_reports._show_run_details(run)
        self.assertIn('Minimum Validation Loss: epoch: 1, accuracy: 50.00%, loss: 0.200000', output.getvalue())
        self.assertIn('Peak Validation Accuracy: epoch: 2, accuracy: 100.00%', output.getvalue())

    def test_project_displays_use_same_saved_logits_and_loader(self):
        run = self.make_run()
        loader = object()
        scores = object()
        with patch.object(project_reports, 'display') as display, \
             patch.object(project_reports.metrics, 'plot_misclassified_digit', return_value=None) as errors, \
             patch.object(project_reports.models, 'inspect_last_validation_prediction', return_value=(5, 5, scores)) as last, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            project_reports.show_run_details(run, loader)
        errors.assert_called_once_with(None, loader, digit=3, max_images=10, validation_logits=run['logits'])
        last.assert_called_once_with(run['logits'], run['labels'])
        self.assertIs(display.call_args.args[0], scores)
        self.assertIn('Actual digit: 5 | Predicted digit: 5', output.getvalue())

    def test_general_report_returns_verified_loaded_objects_without_reloading(self):
        run = self.make_run()
        images = torch.zeros(2, 1, 28, 28)
        loader = DataLoader(TensorDataset(images, run['labels']), batch_size=2)
        run['validation_sha256'] = hashlib.sha256(images.numpy().tobytes() + run['labels'].numpy().tobytes()).hexdigest()
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            run['sweep_directory'] = str(directory)
            (directory / 'status.json').write_text(json.dumps({
                'status': 'completed', 'completed_runs': [{'validation_outputs': 'saved.pt'}],
            }))
            with patch.object(model_reports.pd, 'read_csv'), \
                 patch.object(model_reports.models, 'build_data_loaders', return_value=(None, loader)), \
                 patch.object(model_reports, 'load_run', return_value=run) as load, \
                 patch.object(model_reports, '_show_run_details') as general, \
                 patch.object(model_reports, 'display'), \
                 contextlib.redirect_stdout(io.StringIO()):
                details = model_reports.show_results(directory)
            load.assert_called_once_with('saved.pt')
            general.assert_called_once_with(run)
            self.assertIs(details[0][0], run)
            self.assertIs(details[0][1], loader)

    def test_augmented_comparison_collects_each_unique_group_once(self):
        run = self.make_run()
        selected = [dict(activation='relu', target_learning_rate=.00075,
                         val_accuracy=.5, val_loss=.2, reused=True, run_id=str(i),
                         validation_outputs=f'{i}.pt', results_directory='group') for i in range(2)]
        pair = (run, object())
        with patch.object(augmented_comparison, 'load_run', return_value=run), \
             patch.object(model_reports, 'show_results', return_value=[pair]) as show, \
             patch.object(augmented_comparison, 'display'), \
             contextlib.redirect_stdout(io.StringIO()):
            details = augmented_comparison.show_augmented_comparison(selected)
        show.assert_called_once_with('group')
        self.assertIs(details[0], pair)

    def test_empty_reports_and_notebook_composition(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(model_reports.show_results(), [])
            self.assertEqual(augmented_comparison.show_augmented_comparison([]), [])
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / 'notebooks/05_bespoke_conventional_cnn_performance.ipynb').read_text(encoding="utf-8"))
        code = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
        self.assertIn('from scripts.project import digit_project_notebook_helpers as notebook_helpers', code)
        self.assertEqual(code.count('notebook_helpers.show_run_details(run, loader)'), 3)
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), '<notebook05>', 'exec')


if __name__ == '__main__':
    unittest.main()
