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
    def run_fixture(self, directory, scores, *, rotate=False):
        model = nn.Linear(1, 2, bias=False)
        labels = torch.tensor([1, 0, 0])
        loader = DataLoader(TensorDataset(torch.ones(3, 1), labels), batch_size=2)
        epoch = 0
        def train(*args, **kwargs):
            nonlocal epoch
            epoch += 1
            with torch.no_grad(): model.weight.fill_(epoch)
            return 3., 1
        def validate(*args):
            loss, correct = scores[epoch-1]
            # Distinguish both the epoch and sample order in uneven batches.
            truth = labels.roll(epoch - 1) if rotate else labels
            predicted = truth.clone()
            predicted[correct:] = 1 - predicted[correct:]
            row = torch.tensor([0., 10., 20.]) + epoch
            logits = torch.stack((row, row + 2 * predicted - 1), dim=1)
            return loss * 3, correct, list(logits.split(2)), list(truth.split(2))
        with patch('scripts.model.digit_model_train.get_training_device', return_value=torch.device('cpu')), patch('scripts.model.digit_model_train.train_one_epoch', side_effect=train), patch('scripts.model.digit_model_train.validate_one_epoch', side_effect=validate):
            return train_model(model, loader, loader, nn.CrossEntropyLoss(reduction='none'), len(scores), directory/'checkpoint.pt')

    def test_winners_after_each_transition(self):
        # Validation loss, correct count, expected loss and accuracy winners.
        cases = [
            (0.500, 1, 1, 1),
            (0.250, 1, 2, 2),  # both improve on an accuracy tie
            (0.125, 0, 3, 2),  # loss only
            (0.750, 3, 3, 4),  # accuracy only
            (0.375, 3, 3, 5),  # same accuracy, lower loss
            (0.375, 3, 3, 5),  # exact tie
            (0.125, 2, 3, 5),  # equal minimum loss
            (0.500, 1, 3, 5),  # neither improves
        ]
        scores, expected = [], []
        for epoch, (loss, correct, low, high) in enumerate(cases, 1):
            scores.append((loss, correct))
            expected.append(dict(epoch=epoch, train_loss=1., train_accuracy=1 / 3,
                                 val_loss=loss, val_accuracy=correct / 3))
            with self.subTest(epoch=epoch), TemporaryDirectory() as folder:
                directory = Path(folder)
                model, history, best, logits, labels = self.run_fixture(
                    directory, scores, rotate=True
                )
                self.assertFalse(model.training)
                self.assertEqual(history, expected)
                self.assertEqual(best, low)
                self.assertTrue(torch.equal(model.weight, torch.full_like(model.weight, low)))
                peak = torch.load(directory / 'checkpoint_accuracy_output.pt', weights_only=True)
                self.assertEqual(peak['checkpoint_selection'], 'highest_validation_accuracy')
                accuracy_path = directory / 'checkpoint_accuracy.pt'
                self.assertEqual(peak['checkpoint_path'], str(accuracy_path.resolve()))
                self.assertEqual(peak['best_epoch'], high)
                self.assertEqual(peak['metrics'], expected[high - 1])
                self.assertEqual(peak['history'], expected)
                for path, winner, rows, truth in (
                    ('checkpoint.pt', low, logits, labels),
                    ('checkpoint_accuracy.pt', high, peak['logits'], peak['labels']),
                ):
                    state = torch.load(directory / path, weights_only=True)
                    self.assertEqual(set(state), {'weight'})
                    torch.testing.assert_close(state['weight'], torch.full((2, 1), float(winner)))
                    target = torch.tensor([1, 0, 0]).roll(winner - 1)
                    torch.testing.assert_close(truth, target)
                    first = torch.tensor([0., 10., 20.]) + winner
                    signs = 2 * target - 1
                    winner_correct = scores[winner - 1][1]
                    signs[winner_correct:] *= -1
                    torch.testing.assert_close(rows, torch.stack((first, first + signs), dim=1))

    def test_selections_ties_metadata_and_reader(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            model, history, epoch, logits, labels = self.run_fixture(directory, [(0.1, 1), (0.4, 2), (0.3, 2), (0.3, 2)])
            self.assertEqual(epoch, 1)
            self.assertTrue(torch.equal(model.weight, torch.ones_like(model.weight)))
            self.assertEqual(logits[0, 0], 1)
            peak_path = directory/'checkpoint_accuracy_output.pt'
            peak = load_run(peak_path, root=directory)
            self.assertEqual(peak['best_epoch'], 3)
            self.assertEqual(peak['metrics'], history[2])
            self.assertEqual(peak['logits'][0, 0], 3)
            self.assertTrue(torch.equal(torch.load(peak['checkpoint_path'], weights_only=True)['weight'], torch.full_like(model.weight, 3)))
            artifact = {'checkpoint_path': str(directory/'checkpoint.pt'), 'best_epoch': epoch, 'history': history, 'logits': logits, 'labels': labels, 'model_config': {'model_name':'bespoke'}, 'seed':42, 'training_config':{'checkpoint_selection':'lowest_validation_loss'}}
            torch.save(artifact, directory/'output.pt')
            save_run_record(directory, artifact)
            peak = load_run(peak_path, root=directory)
            self.assertEqual(peak['model_config'], artifact['model_config'])
            self.assertEqual(peak['seed'],42)
            self.assertEqual(peak['best_epoch'],3)
            self.assertEqual(peak['training_config']['checkpoint_selection'],'highest_validation_accuracy')
            self.assertEqual(Path(peak['checkpoint_path']).name,'checkpoint_accuracy.pt')
            primary = load_run(directory, root=directory)
            self.assertEqual(Path(primary['checkpoint_path']).name, 'checkpoint.pt')
            self.assertEqual(primary['best_epoch'], 1)
            self.assertEqual(primary['training_config']['checkpoint_selection'], 'lowest_validation_loss')
            self.assertEqual(peak['metrics'], history[2])
            self.assertEqual(peak['logits'][0, 0], 3)
            for record in (primary, peak):
                self.assertEqual(record['history'], history)
                torch.testing.assert_close(record['labels'], labels)
            torch.testing.assert_close(primary['logits'], logits)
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
            self.assertEqual(load_run(directory/'checkpoint_accuracy_output.pt', root=directory)['best_epoch'],2)

    def test_each_collision_blocks_training(self):
        for name in ('checkpoint.pt', 'checkpoint_accuracy.pt', 'checkpoint_accuracy_output.pt'):
            with self.subTest(name=name), TemporaryDirectory() as folder:
                directory = Path(folder)
                target = directory / name
                target.write_bytes(b'keep')
                loader = DataLoader(TensorDataset(torch.ones(1, 1), torch.tensor([0])))
                with (
                    patch('scripts.model.digit_model_train.get_training_device', return_value=torch.device('cpu')),
                    patch('scripts.model.digit_model_train.train_one_epoch') as train,
                    patch('scripts.model.digit_model_train.validate_one_epoch') as validate,
                ):
                    with self.assertRaises(FileExistsError):
                        train_model(nn.Linear(1, 2), loader, loader,
                                    nn.CrossEntropyLoss(reduction='none'), 1, directory / 'checkpoint.pt')
                train.assert_not_called()
                validate.assert_not_called()
                self.assertEqual(list(directory.iterdir()), [target])
                self.assertEqual(target.read_bytes(), b'keep')

if __name__ == '__main__': unittest.main()
