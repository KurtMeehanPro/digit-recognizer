"""Verify managed-sweep locking without a dataset or accelerator."""

import errno
import os
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts.project.sweep import digit_project_lr_activation_sweep as sweep
from scripts.project.sweep.digit_project_sweep_lock import (
    _lock_windows, _PID_LOCK_BYTE, exclusive_sweep_lock,
)


class SweepLockTests(unittest.TestCase):
    def test_second_process_backs_off_and_can_acquire_after_release(self):
        child = (
            "from pathlib import Path; import sys\n"
            "from scripts.project.sweep.digit_project_sweep_lock import exclusive_sweep_lock\n"
            "try:\n"
            "    with exclusive_sweep_lock(Path(sys.argv[1])): print('acquired')\n"
            "except BlockingIOError: print('busy')\n"
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root / "data/runs/experiments/bespoke_lr_sweep_test"
            directory.mkdir(parents=True)
            path = directory / ".sweep.lock"
            def probe():
                return subprocess.run(
                    [sys.executable, "-B", "-c", child, str(path)],
                    cwd=Path(__file__).resolve().parents[1], check=True,
                    capture_output=True, text=True, timeout=10,
                ).stdout.strip()

            with patch.object(sweep, "PROJECT_ROOT", root):
                with self.assertRaisesRegex(RuntimeError, "simulated failure"):
                    with exclusive_sweep_lock(path, record_pid=True):
                        self.assertEqual(probe(), "busy")
                        self.assertEqual(sweep.active_sweep_directories(), [directory])
                        raise RuntimeError("simulated failure")
                self.assertEqual(path.read_text().strip(), str(os.getpid()))
                self.assertEqual(probe(), "acquired")
                self.assertEqual(sweep.active_sweep_directories(), [])

    def test_managed_start_is_exclusive_before_any_experiment_exists(self):
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted), TemporaryDirectory() as folder:
                root = Path(folder)
                experiments = root / "data/runs/experiments"
                ready = root / "checked-active-sweeps"
                release = root / "release"
                with subprocess.Popen(
                    self.managed_command(root, "owner"), cwd=Path(__file__).resolve().parents[1],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ) as owner:
                    try:
                        deadline = time.monotonic() + 15
                        while not ready.exists() and owner.poll() is None and time.monotonic() < deadline:
                            time.sleep(0.02)
                        self.assertTrue(ready.exists(), "Owner never reached its empty active-sweep check")
                        self.assertEqual(list(experiments.glob("bespoke_lr_sweep_*")), [])
                        loser = self.run_managed_child(root, "contender")
                        self.assertEqual(loser.returncode, 2, loser.stderr)
                        self.assertIn("A managed sweep is already running", loser.stderr)
                        self.assertNotIn("Traceback", loser.stderr)
                        self.assertFalse((root / "trained-contender").exists())
                        self.assertEqual(list(experiments.glob("bespoke_lr_sweep_*")), [])

                        if interrupted:
                            owner.terminate()
                        else:
                            release.touch()
                        stdout, stderr = owner.communicate(timeout=15)
                        self.assertEqual(owner.returncode == 0, not interrupted, stdout + stderr)
                        self.assertEqual((root / "trained-owner").exists(), not interrupted)

                        later = self.run_managed_child(root, "later")
                        self.assertEqual(later.returncode, 0, later.stderr)
                        self.assertTrue((root / "trained-later").exists())
                        self.assertEqual(len(list(experiments.glob("bespoke_lr_sweep_*"))), 1 if interrupted else 2)
                    finally:
                        if owner.poll() is None:
                            owner.kill()
                            owner.communicate(timeout=15)

    def test_managed_start_still_respects_legacy_locks(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            legacy = root / "data/runs/experiments/bespoke_lr_sweep_legacy"
            legacy.mkdir(parents=True)
            with exclusive_sweep_lock(legacy / ".sweep.lock", record_pid=True):
                child = self.run_managed_child(root, "contender")
                self.assertEqual(child.returncode, 2, child.stderr)
                self.assertIn(str(legacy), child.stderr)
                self.assertFalse((root / "trained-contender").exists())
                self.assertEqual(list(legacy.parent.glob("bespoke_lr_sweep_*")), [legacy])
            later = self.run_managed_child(root, "later")
            self.assertEqual(later.returncode, 0, later.stderr)
            self.assertTrue((root / "trained-later").exists())

    def test_managed_training_error_is_not_misreported_as_lock_contention(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            child = self.run_managed_child(root, "fail")
            self.assertNotEqual(child.returncode, 0)
            self.assertIn("BlockingIOError: simulated training I/O", child.stderr)
            self.assertNotIn("A managed sweep is already running", child.stderr)
            self.assertEqual(self.run_managed_child(root, "later").returncode, 0)

    @staticmethod
    def managed_command(root, role):
        child = """\
from pathlib import Path
import sys
import time
from scripts.project.sweep import digit_project_lr_activation_sweep as sweep
from scripts.project.sweep.digit_project_sweep_cli import main

root, role = Path(sys.argv[1]), sys.argv[2]
sweep.PROJECT_ROOT = root
if role == "owner":
    scan = sweep.active_sweep_directories

    def pause_after_scan():
        active = scan()
        assert not active
        (root / "checked-active-sweeps").touch()
        deadline = time.monotonic() + 30
        while not (root / "release").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Owner was not released")
            time.sleep(0.02)
        return active

    sweep.active_sweep_directories = pause_after_scan

def fake_training(directory, *, resume):
    if role == "fail":
        raise BlockingIOError("simulated training I/O")
    (root / f"trained-{role}").touch()

sweep.execute_sweep = fake_training
sys.argv = ["sweep", "--run", "--epochs", "1"]
main()
"""
        return [sys.executable, "-B", "-c", child, str(root), role]

    def run_managed_child(self, root, role):
        return subprocess.run(
            self.managed_command(root, role), cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=15,
        )

    @unittest.skipIf(os.name == "nt", "POSIX flock supports read-only probes")
    def test_scan_accepts_read_only_inactive_lock_without_editing_it(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root / "data/runs/experiments/bespoke_lr_sweep_old"
            directory.mkdir(parents=True)
            lock_path = directory / ".sweep.lock"
            lock_path.write_bytes(b"12345")
            lock_path.chmod(0o444)
            try:
                with (
                    patch.object(sweep, "PROJECT_ROOT", root),
                    patch.object(type(lock_path), "open", autospec=True, side_effect=type(lock_path).open) as opened,
                ):
                    self.assertEqual(sweep.active_sweep_directories(), [])
                    opened.assert_called_once_with(lock_path, "rb", buffering=0)
                self.assertEqual(lock_path.read_bytes(), b"12345")
            finally:
                lock_path.chmod(0o644)

    def test_windows_lock_normalizes_contention_but_not_other_errors(self):
        handle, backend = Mock(), Mock()
        handle.fileno.return_value = 8
        backend.locking.side_effect = OSError(errno.EACCES, "already locked")
        with self.assertRaises(BlockingIOError):
            _lock_windows(handle, backend)
        handle.seek.assert_called_once_with(_PID_LOCK_BYTE)
        backend.locking.assert_called_once_with(8, backend.LK_NBLCK, 1)
        backend.locking.side_effect = OSError(errno.EBADF, "bad descriptor")
        with self.assertRaises(OSError) as error:
            _lock_windows(handle, backend)
        self.assertEqual(error.exception.errno, errno.EBADF)
