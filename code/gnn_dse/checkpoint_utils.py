"""Atomic checkpoint saving.

torch.save() writes directly to its destination path -- not atomic. A
reader (or an external process like a periodic S3 sync) can observe a
truncated/partial file while the write is in progress. Confirmed to
actually happen: 2026-12-09, HARP seed789's periodic S3 sync caught a
checkpoint mid-write, uploaded the partial file, and a later resume
attempt failed with torch's EOFError on load -- unrecoverable, since S3
versioning wasn't enabled on the bucket either. atomic_save() closes this
class of bug: write to a temp file in the same directory (so the rename
is on the same filesystem, hence atomic on POSIX), then os.replace() into
the final path. Any reader always sees either the fully-old file or the
fully-new file, never a partial one.
"""
import os
import tempfile

import torch


def atomic_save(obj, path):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=os.path.basename(path) + ".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
