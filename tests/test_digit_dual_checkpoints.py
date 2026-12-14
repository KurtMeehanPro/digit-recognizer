"""Both selections retain matching weights, metrics and predictions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scripts.model.digit_model_train import train_model
from scripts.model.digit_model_runs import load_run, save_run_record


class DualCheckpointTests(unittest.TestCase):
    def run_fixture(self, directory, scores):
        model = nn.Linear(1, 2, bias=False)
        labels = torch.tensor([0, 1])
        loader = DataLoader(TensorDataset(torch.ones(2, 1), labels), batch_size=2)
        epoch = 0
        def train(*args, **kwargs):
            nonlocal epoch
            epoch += 1
            with torch.no_grad(): model.weight.fill_(epoch)
            return 2., 1
        def validate(*args):
            loss, correct = scores[epoch-1]
            return loss * 2, correct, [torch.full((2, 2), float(epoch))], [labels]
        with patch('scripts.model.digit_model_train.get_training_device', return_value=torch.device('cpu')), patch('scripts.model.digit_model_train.train_one_epoch', side_effect=train), patch('scripts.model.digit_model_train.validate_one_epoch', side_effect=validate):
            return train_model(model, loader, loader, nn.CrossEntropyLoss(reduction='none'), len(scores), directory/'checkpoint.pt')

    def test_selections_ties_metadata_and_reader(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            model, history, epoch, logits, labels = self.run_fixture(directory, [(0.1, 1), (0.4, 2), (0.3, 2), (0.3, 2)])
            self.assertEqual(epoch, 1)
            self.assertTrue(torch.equal(model.weight, torch.ones_like(model.weight)))
            self.assertEqual(logits[0, 0], 1)
            peak_path = directory/'checkpoint_accuracy_output.pt'
            peak = load_run(peak_path)
            self.assertEqual(peak['best_epoch'], 3)
            self.assertEqual(peak['metrics'], history[2])
            self.assertEqual(peak['logits'][0, 0], 3)
            self.assertTrue(torch.equal(torch.load(peak['checkpoint_path'], weights_only=True)['weight'], torch.full_like(model.weight, 3)))
            artifact = {'checkpoint_path': str(directory/'checkpoint.pt'), 'best_epoch': epoch, 'history': history, 'logits': logits, 'labels': labels, 'model_config': {'model_name':'bespoke'}, 'seed':42, 'training_config':{'checkpoint_selection':'lowest_validation_loss'}}
            torch.save(artifact, directory/'output.pt')
            save_run_record(directory, artifact)
            peak = load_run(peak_path)
            self.assertEqual(peak['model_config'], artifact['model_config'])
            self.assertEqual(peak['seed'],42)
            self.assertEqual(peak['best_epoch'],3)
            self.assertEqual(peak['training_config']['checkpoint_selection'],'highest_validation_accuracy')
            self.assertEqual(Path(peak['checkpoint_path']).name,'checkpoint_accuracy.pt')
            self.assertEqual(Path(load_run(directory)['checkpoint_path']).name,'checkpoint.pt')
            self.assertEqual(load_run(directory)['best_epoch'],1)
            before = {p.name:p.read_bytes() for p in directory.iterdir() if p.is_file()}
            with self.assertRaises(FileExistsError): self.run_fixture(directory, [(0.1, 1)])
            self.assertEqual(before,{p.name:p.read_bytes() for p in directory.iterdir() if p.is_file()})

    def test_same_epoch_can_win_both(self):
        with TemporaryDirectory() as folder:
            directory=Path(folder)
            self.run_fixture(directory, [(0.2,1),(0.1,2)])
            loss=torch.load(directory/'checkpoint.pt',weights_only=True)
            peak=torch.load(directory/'checkpoint_accuracy.pt',weights_only=True)
            self.assertTrue(torch.equal(loss['weight'],peak['weight']))
            self.assertEqual(load_run(directory/'checkpoint_accuracy_output.pt')['best_epoch'],2)

    def test_companion_collision_blocks_training(self):
        with TemporaryDirectory() as folder:
            directory=Path(folder)
            target=directory/'checkpoint_accuracy.pt';target.write_bytes(b'keep')
            with self.assertRaises(FileExistsError): self.run_fixture(directory,[(0.1,1)])
            self.assertEqual(target.read_bytes(),b'keep')
            self.assertFalse((directory/'checkpoint.pt').exists())

if __name__ == '__main__': unittest.main()
