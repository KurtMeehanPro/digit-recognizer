"""Keep sweep trials comparable and catch changes to protected files.

The sweep compares fingerprints of each trial's starting model state and
first-epoch training order so it can compare results from the same starting
conditions. It also fingerprints selected files before training and checks
them afterward to catch anything that changed or went missing.
"""

import hashlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset


def state_fingerprint(model):
    """Hash the model's starting weights and other saved tensor values.

    Before training, each trial gets a fresh model. The sweep compares its
    fingerprint with the first trial's. They should match exactly, so one
    trial doesn't get a luckier starting point.
    """
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def order_fingerprint(loader):
    """Check that trials use a consistent training order for comparison.

    We want the training data in the same order across trials. The data
    loader shuffles the examples based on a seed. When the sweep uses the
    same seed, the first epoch should see the examples in the same order
    in every trial. Return a fingerprint of that order for comparison.
    """
    generator = torch.Generator()
    generator.set_state(loader.generator.get_state())
    probe = DataLoader(TensorDataset(torch.arange(len(loader.dataset))),
                       batch_size=loader.batch_size, shuffle=True, generator=generator)
    indices = torch.cat([batch[0] for batch in probe])
    return hashlib.sha256(indices.numpy().tobytes()).hexdigest()


def capture_protected_files(root, patterns, *, additional_file_paths=()):
    """Take a snapshot of files the sweep should leave alone.

    Find files matching the patterns under root and add any explicit paths.
    Record each existing file's path and content fingerprint so the sweep
    can check afterward whether a file changed or went missing.
    """
    files = [path for pattern in patterns for path in root.glob(pattern)]
    files.extend(additional_file_paths)
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files if path.is_file()}


def verify_protected_files(fingerprints):
    """Check that protected files are unchanged after the sweep.

    Compare each file with its fingerprint from before the sweep.
    Raise an error if a file is missing or its contents have changed.
    """
    for name, expected in fingerprints.items():
        path = Path(name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise AssertionError(f"Protected file changed: {path}")
