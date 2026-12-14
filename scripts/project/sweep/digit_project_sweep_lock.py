"""Provide a nonblocking, process-owned lock for managed sweeps."""

from contextlib import contextmanager
import errno
import os

if os.name == "nt":
    import msvcrt
else:
    import fcntl


# Windows reserves this byte beyond the PID text. It does not extend the file.
_PID_LOCK_BYTE = 4096


def _lock_windows(handle, backend):
    handle.seek(_PID_LOCK_BYTE)
    try:
        backend.locking(handle.fileno(), backend.LK_NBLCK, 1)
    except OSError as error:
        if error.errno == errno.EACCES:
            raise BlockingIOError(errno.EAGAIN, "Sweep lock is already held") from error
        raise


@contextmanager
def exclusive_sweep_lock(path, *, record_pid=False):
    """Acquire immediately or raise BlockingIOError; never delete the lock file.

    Existing PID text is changed only after acquisition. A probe never creates
    a file or edits its contents. Closing the handle releases the OS lock even
    if the owner exits unexpectedly.
    """
    if record_pid:
        def open_or_create(filename, flags):
            return os.open(filename, (flags & ~os.O_TRUNC) | os.O_CREAT, 0o666)

        file = open(path, "w+b", buffering=0, opener=open_or_create)
    else:
        # POSIX flock can probe an existing lock with read access only.
        # Windows byte-range locking uses a writable handle.
        file = path.open("r+b" if os.name == "nt" else "rb", buffering=0)

    with file as handle:
        if os.name == "nt":
            _lock_windows(handle, msvcrt)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if record_pid:
                handle.seek(0)
                if os.name == "nt":
                    pid = str(os.getpid()).encode("ascii")
                    # Keep the file short even when replacing a longer PID.
                    handle.seek(0, os.SEEK_END)
                    width = max(handle.tell(), len(pid))
                    handle.seek(0)
                    handle.write(pid.ljust(width, b" "))
                else:
                    handle.truncate()
                    handle.write(str(os.getpid()).encode("ascii"))
            yield
        finally:
            if os.name == "nt":
                handle.seek(_PID_LOCK_BYTE)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
