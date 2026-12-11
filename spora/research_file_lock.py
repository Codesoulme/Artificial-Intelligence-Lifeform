"""Small cross-platform exclusive file lock for local memory writes."""

from contextlib import contextmanager
import os
from pathlib import Path
import time

if os.name == 'nt':
    import msvcrt
else:
    import fcntl


@contextmanager
def exclusive_file_lock(path, *, timeout=20., poll=.05):
    path = Path(path)
    if not 0 < poll < timeout:
        raise ValueError('Invalid file lock timing')
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a+b')
    try:
        if os.fstat(handle.fileno()).st_size == 0:
            handle.write(b'\0')
            handle.flush()
        deadline = time.monotonic() + timeout
        while True:
            try:
                handle.seek(0)
                if os.name == 'nt':
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'Timed out waiting for memory lock {path}') from error
                time.sleep(poll)
        yield
    finally:
        try:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()
