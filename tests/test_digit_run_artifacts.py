"""Saved-run storage and capture checks; no training or real dataset access."""
import contextlib
import io
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import torch
import pandas as pd
from scripts.project.sweep import digit_project_lr_activation_sweep as sweep
from scripts.dataset.digit_dataset_config import PIXEL_COLUMNS

from scripts.model import digit_model_runs as records


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RunArtifactTests(unittest.TestCase):
    def test_checkpoint_only_run_is_not_discovered_or_overwritten(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            rid = '20261030_123456_deadbeef'
            checkpoint, _ = records.allocate_run(rid, root)
            directory = checkpoint.parent
            torch.save({'w': torch.ones(1)}, checkpoint)
            records.write_run_readme(directory, status='checkpoint_only_incomplete')
            self.assertFalse((directory/'record.json').exists())
            self.assertIn('Incomplete: checkpoint only',(directory/'README.md').read_text())
            self.assertEqual(list(records.iter_validation_paths(root)),[])
            with self.assertRaises(FileExistsError):records.allocate_run(rid,root)

    def test_runner_captures_flat_record_and_resume_reuses_without_training(self):
        with TemporaryDirectory() as folder:
            root=Path(folder).resolve();group=root/'data/runs/experiments/bespoke_lr_sweep_test';group.mkdir(parents=True)
            raw=root/'data/raw/train.csv';raw.parent.mkdir(parents=True)
            frame=pd.DataFrame(0,index=range(100),columns=PIXEL_COLUMNS);frame['label']=[i%10 for i in range(100)];frame.to_csv(raw,index=False)
            source_names=['scripts/project/sweep/digit_project_lr_activation_sweep.py','scripts/project/sweep/digit_project_fingerprints_and_protection.py',
                          'scripts/project/sweep/digit_project_sweep_cli.py','scripts/project/sweep/digit_project_sweep_reports.py',
                          'scripts/model/digit_model_train.py',
                          'scripts/model/digit_model_definitions.py','scripts/model/digit_model_metrics.py','scripts/model/digit_model_runs.py']
            for name in source_names:
                source=root/name;source.parent.mkdir(parents=True,exist_ok=True);source.write_text('# source hash fixture\n')
            def fake_train(model,train,val,loss,epochs,checkpoint,**kwargs):
                # Exercise the real storage/orchestration route, not model fitting.
                torch.save(model.state_dict(),checkpoint)
                labels=val.dataset.tensors[1];logits=torch.zeros(len(labels),10)
                print('Synthetic capture marker; no optimizer steps')
                return model,[{'epoch':1,'train_loss':2.3,'val_loss':2.3,'train_accuracy':.1,'val_accuracy':.1}],1,logits,labels
            from contextlib import ExitStack
            with ExitStack() as stack:
                for name,value in {'PROJECT_ROOT':root,'__file__':str(root/source_names[0]),'EPOCHS':1,
                                   'TARGET_RATES':(.00075,),'ACTIVATIONS':('relu',),'MODEL_NAME':'bespoke'}.items():
                    stack.enter_context(patch.object(sweep,name,value))
                stack.enter_context(patch.object(sweep,'get_training_device',return_value=torch.device('mps')))
                stack.enter_context(patch.object(sweep,'synchronize'))
                stack.enter_context(patch.object(sweep.torch.mps,'empty_cache'))
                stack.enter_context(patch.object(sweep,'save_comparison'))
                train=stack.enter_context(patch.object(sweep,'train_model',side_effect=fake_train))
                with contextlib.redirect_stdout(io.StringIO()):sweep.execute_sweep(group)
                row=json.loads((group/'status.json').read_text())['completed_runs'][0]
                directory=root/'data/runs'/row['run_id']
                self.assertEqual(Path(row['checkpoint_path']),directory/'checkpoint.pt')
                self.assertEqual(Path(row['validation_outputs']),directory/'output.pt')
                self.assertIn('Synthetic capture marker',(directory/'run.log').read_text())
                for name in ['config.json','history.json','README.md']:
                    self.assertTrue((directory/name).is_file(),name)
                self.assertFalse((directory/'record.json').exists())
                self.assertNotIn('record.json',(directory/'README.md').read_text())
                self.assertIn('**Status:** Completed.',(directory/'README.md').read_text())
                loaded=records.load_run(directory)
                self.assertEqual(loaded['run_id'],row['run_id'])
                self.assertEqual(loaded['sweep_directory'],str(group))
                self.assertEqual(records.load_run(directory)['training_config']['learning_rate'],.00075)
                train.reset_mock()
                with contextlib.redirect_stdout(io.StringIO()):sweep.execute_sweep(group,resume=True)
                train.assert_not_called()
                self.assertEqual(len([p for p in (root/'data/runs').iterdir() if p.name not in {'experiments','unassigned'}]),1)
                self.assertFalse((group/'source_snapshots').exists())
                self.assertFalse((directory/'history.csv').exists())
                self.assertEqual(list(directory.glob('source_*.py')),[])
                self.assertTrue(records.load_run(directory)['source_sha256'])

    def test_failed_runner_keeps_error_in_log_without_record_json(self):
        with TemporaryDirectory() as folder:
            root=Path(folder).resolve();group=root/'experiment';group.mkdir()
            frame=pd.DataFrame(0,index=range(100),columns=PIXEL_COLUMNS)
            frame['label']=[i%10 for i in range(100)]
            failure=RuntimeError('Synthetic training failure')
            from contextlib import ExitStack
            with ExitStack() as stack:
                for name,value in {'EPOCHS':1,'TARGET_RATES':(.00075,),
                                   'ACTIVATIONS':('relu',),'MODEL_NAME':'bespoke'}.items():
                    stack.enter_context(patch.object(sweep,name,value))
                stack.enter_context(patch.object(sweep.pd,'read_csv',return_value=frame))
                stack.enter_context(patch.object(sweep,'get_training_device',return_value=torch.device('mps')))
                stack.enter_context(patch.object(sweep,'synchronize'))
                stack.enter_context(patch.object(sweep,'capture_protected_files',return_value={}))
                stack.enter_context(patch.object(sweep,'unique_run_id',return_value='failed_run'))
                stack.enter_context(patch.object(sweep,'run_paths',side_effect=lambda *a,**kw: records.allocate_run('failed_run',root)))
                train=stack.enter_context(patch.object(sweep,'train_model',side_effect=failure))
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError,'Synthetic training failure'):
                        sweep.execute_sweep(group)
                train.assert_called_once()
            directory=root/'data/runs/failed_run'
            self.assertFalse((directory/'record.json').exists())
            self.assertFalse((directory/'output.pt').exists())
            self.assertIn('RuntimeError: Synthetic training failure',(directory/'run.log').read_text())
            self.assertIn('Interrupted or failed',(directory/'README.md').read_text())
            self.assertNotIn('record.json',(directory/'README.md').read_text())

    def test_reserved_containers_are_never_discovered_as_runs(self):
        with TemporaryDirectory() as folder:
            root=Path(folder).resolve()
            for name in ('unassigned','experiments'):
                container=root/'data/runs'/name;container.mkdir(parents=True)
                (container/'output.pt').write_bytes(b'container, not a readable run')
                self.assertEqual(list(records.iter_validation_paths(root)),[])
                with self.assertRaises(ValueError):records.allocate_run(name,root)
                with self.assertRaisesRegex(ValueError,'not a run'):records.load_run(container)

    def test_relocated_group_resolves_without_rewriting_saved_output(self):
        with TemporaryDirectory() as folder:
            root=Path(folder).resolve();cp,out=records.allocate_run('old_group',root)
            old=root/'data/experiments/sweep';new=root/'data/runs/experiments/sweep';new.mkdir(parents=True)
            artifact={'run_id':'old_group','sweep_directory':str(old),'checkpoint_path':str(cp)}
            torch.save(artifact,out);before=digest(out)
            loaded=records.load_run(out,root=root)
            self.assertEqual(loaded['sweep_directory'],str(new))
            self.assertEqual(digest(out),before)
            self.assertEqual(torch.load(out,weights_only=True)['sweep_directory'],str(old))


    def test_relocated_temp_run_loads_from_old_and_new_paths_without_rewriting(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), TemporaryDirectory() as folder:
                root=Path(folder).resolve(); old=root/'data/tmp/example'; new=root/'tmp/example'
                new.mkdir(parents=True)
                cp=new/('best.pt' if legacy else 'checkpoint.pt')
                out=new/('validation.pt' if legacy else 'output.pt')
                torch.save({'weight':torch.ones(1)},cp)
                artifact={'run_id':'example','checkpoint_path':str(old/cp.name),
                          'sweep_directory':str(old),'scratch_directory':str(old),
                          'experiment_group':str(old)}
                torch.save(artifact,out); before=digest(out)
                for request in (new, old, old/out.name, Path('data/tmp/example'),
                                root/'temp/example', Path('temp/example'), root/'data/temp/example'):
                    loaded=records.load_run(request,root=root)
                    self.assertEqual(loaded['checkpoint_path'],str(cp))
                    for key in ('sweep_directory','scratch_directory','experiment_group'):
                        self.assertEqual(loaded[key],str(new))
                self.assertEqual(digest(out),before)
                self.assertEqual(torch.load(out,weights_only=True)['checkpoint_path'],str(old/cp.name))

    def test_readme_preserves_human_notes_and_describes_incomplete_history(self):
        with TemporaryDirectory() as folder:
            root=Path(folder).resolve();cp,out=records.allocate_run('human_notes',root)
            artifact={'run_id':'human_notes','checkpoint_path':str(cp),'seed':42,
                      'validation_fraction':.2,'best_epoch':3,'history':[],
                      'labels':torch.tensor([0,1]),'logits':torch.zeros(2,10)}
            torch.save({'weight':torch.ones(1)},cp);torch.save(artifact,out)
            readme=cp.parent/'README.md';readme.write_text(readme.read_text()+'\n## Notes\n\nTry a smaller rate next time.\n')
            records.save_run_record(cp.parent,artifact)
            records.write_run_readme(cp.parent)
            text=readme.read_text()
            self.assertEqual(text.count('Try a smaller rate next time.'),1)
            self.assertIn('[checkpoint.pt](checkpoint.pt)',text)
            self.assertIn('[output.pt](output.pt)',text)
            self.assertIn('held-out validation logits',text)
            self.assertIn('No per-epoch history was retained',text)
            self.assertNotIn('record.json',text)
            self.assertFalse((cp.parent/'record.json').exists())
            self.assertFalse((cp.parent/'notes.md').exists())
            self.assertFalse((cp.parent/'provenance.json').exists())

    def test_missing_status_does_not_become_completed_from_history(self):
        with TemporaryDirectory() as folder:
            directory=Path(folder);artifact={'run_id':'unknown','labels':torch.zeros(2,dtype=torch.long),
                'logits':torch.zeros(2,10),'best_epoch':1,'history':[{'epoch':1,'val_loss':.2}]}
            torch.save(artifact,directory/'output.pt')
            records.write_run_readme(directory,artifact)
            self.assertNotIn('Completed',(directory/'README.md').read_text())
            records.write_run_readme(directory,artifact,status='interrupted_or_failed')
            records.write_run_readme(directory,artifact)
            self.assertIn('Interrupted or failed',(directory/'README.md').read_text())
            self.assertNotIn('Completed',(directory/'README.md').read_text())
