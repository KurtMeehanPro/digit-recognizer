"""Check optional warmup and sweep isolation without dataset training."""
from itertools import islice
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scripts.model.digit_model_train import seed_training, train_model, build_model
from scripts.model.digit_model_training_options import linear_warmup_rate
from scripts.project.sweep.digit_project_lr_activation_sweep import order_fingerprint, run_paths, state_fingerprint, unique_run_id


class WarmupTests(unittest.TestCase):
    def test_step_endpoints_and_hold(self):
        for warmup_steps in (0, 1, 100, 158, 1733):
            schedule = linear_warmup_rate(.001, warmup_steps)
            for step in range(1, warmup_steps + 101):
                expected = .001 if not warmup_steps else .001 * min(step / warmup_steps, 1.0)
                self.assertEqual(next(schedule), expected)

    def test_existing_update_offsets_match_original_formula(self):
        for warmup_steps in (0, 1, 100, 1733):
            for offset in (0, 1, 99, 100, 1732, 1733, 1800):
                schedule = linear_warmup_rate(.001, warmup_steps)
                # Advance the same iterator, rather than restarting at an epoch boundary.
                for _ in islice(schedule, offset):
                    pass
                rates = list(islice(schedule, 10))
                expected = [.001 if not warmup_steps else .001 * min(step / warmup_steps, 1.0)
                            for step in range(offset + 1, offset + 11)]
                self.assertEqual(rates, expected)

    def test_invalid_generator_settings(self):
        for args in ((0, 2), (-.1, 2), (float('nan'), 2),
                     (float('inf'), 2), (.1, -2), (.1, 2.5)):
            with self.assertRaises(ValueError):
                next(linear_warmup_rate(*args))

    def test_schedule_uses_global_update_count(self):
        rates = []
        original = torch.optim.Adam
        class RecordingAdam(original):
            def step(self, *args, **kwargs):
                rates.append(self.param_groups[0]['lr'])
                return super().step(*args, **kwargs)
        seed_training(42)
        loader = DataLoader(TensorDataset(torch.randn(8, 2), torch.arange(8) % 2), batch_size=2)
        with tempfile.TemporaryDirectory() as folder, patch('scripts.model.digit_model_train.get_training_device', return_value=torch.device('cpu')), patch('torch.optim.Adam', RecordingAdam):
            model, history, *_ = train_model(nn.Linear(2, 2), loader, loader, nn.CrossEntropyLoss(reduction='none'), 3, Path(folder)/'best.pt', learning_rate=.001, warmup_fraction=.5, weight_decay=0)
        self.assertEqual(len(rates), 12)
        self.assertEqual(rates, [.001 * min(step/6, 1.0) for step in range(1, 13)])
        self.assertEqual(history[-1]['optimizer_steps_completed'], 12)
        for index, epoch in enumerate(history):
            self.assertEqual(epoch['learning_rate_first'], rates[index * 4])
            self.assertEqual(epoch['learning_rate_last'], rates[index * 4 + 3])

    def test_zero_warmup_keeps_constant_rate_and_history_shape(self):
        rates = []
        original = torch.optim.Adam
        class RecordingAdam(original):
            def step(self, *args, **kwargs):
                rates.append(self.param_groups[0]['lr'])
                return super().step(*args, **kwargs)
        seed_training(42)
        loader = DataLoader(TensorDataset(torch.randn(4, 2), torch.arange(4) % 2), batch_size=2)
        with tempfile.TemporaryDirectory() as folder, patch('scripts.model.digit_model_train.get_training_device', return_value=torch.device('cpu')), patch('torch.optim.Adam', RecordingAdam):
            _, history, *_ = train_model(nn.Linear(2, 2), loader, loader, nn.CrossEntropyLoss(reduction='none'), 2, Path(folder)/'best.pt', learning_rate=.001, warmup_fraction=0)
        self.assertEqual(rates, [.001] * 4)
        for epoch in history:
            self.assertNotIn('learning_rate_first', epoch)
            self.assertNotIn('learning_rate_last', epoch)
            self.assertNotIn('optimizer_steps_completed', epoch)

    def test_matching_initialization_and_order_without_consuming_generator(self):
        fingerprints=[]
        for activation in ('relu','tanh'):
            seed_training(42)
            fingerprints.append(state_fingerprint(build_model('bespoke_upsampling',activation=activation)))
        self.assertEqual(*fingerprints)
        loader=DataLoader(TensorDataset(torch.arange(20)),batch_size=4,shuffle=True,generator=torch.Generator().manual_seed(42))
        before=loader.generator.get_state().clone()
        first=order_fingerprint(loader)
        self.assertTrue(torch.equal(before,loader.generator.get_state()))
        self.assertEqual(first,order_fingerprint(loader))
        same=DataLoader(TensorDataset(torch.arange(20)),batch_size=4,shuffle=True,generator=torch.Generator().manual_seed(42))
        self.assertEqual(first,order_fingerprint(same))

    def test_unique_pair_paths_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);identifier=unique_run_id()
            first=run_paths(identifier,root)
            second=run_paths(unique_run_id(),root)
            self.assertNotEqual(first,second)
            self.assertNotEqual(identifier,unique_run_id())
            first[0].parent.mkdir(parents=True,exist_ok=True);first[0].write_bytes(b'old')
            with self.assertRaises(FileExistsError):run_paths(identifier,root)


if __name__ == '__main__':unittest.main()
