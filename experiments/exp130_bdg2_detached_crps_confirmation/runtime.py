"""EXP123 local immutable-source, hashing and recovery helpers."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
from contextlib import contextmanager

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


@contextmanager
def experiment_lock():
    """Hold one Windows file lock across preflight, formal run, or verification."""
    import msvcrt
    handle=(HERE/'.execution.lock').open('a+b')
    handle.seek(0,2)
    if handle.tell()==0:
        handle.write(b'0');handle.flush()
    handle.seek(0)
    try:
        try:
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as error:
            raise RuntimeError('Another EXP123 process holds the execution lock') from error
        try:
            yield
        finally:
            handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
    finally:
        handle.close()


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def source_check():
    manifest = read(HERE / 'source_manifest.json')
    for relative, expected in manifest['files'].items():
        path = (HERE / relative).resolve()
        if not path.is_relative_to(HERE) or sha(path) != expected:
            raise RuntimeError('Frozen source mismatch: ' + relative)
    return manifest


def output_hashes(output):
    output = Path(output)
    return {p.relative_to(output).as_posix(): sha(p) for p in sorted(output.rglob('*'))
            if p.is_file() and p != output/'output_manifest.json'}


def deterministic(device='cuda'):
    import torch
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError('CUBLAS_WORKSPACE_CONFIG must be frozen before importing torch')
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Frozen CUDA device unavailable; do not silently change experiment')
    return {'torch': torch.__version__, 'device': device,
            'device_name': torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
            'threads': torch.get_num_threads(), 'deterministic_algorithms': True,
            'tf32': False, 'python': sys.executable}
