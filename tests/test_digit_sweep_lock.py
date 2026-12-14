"""Verify managed-sweep locking without a dataset or accelerator."""

import errno
import os
from pathlib import Path
import subprocess
import sys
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
