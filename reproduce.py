"""Score the manuscript's frozen predictions using a separately supplied original archive."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'replay_code'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path,
                        help='Directory containing the extracted BDG2_COFACTOR_REPRODUCTION_20261125 archive')
    parser.add_argument('--output', required=True, type=Path, help='New output directory')
    args=parser.parse_args()
    inputs=args.inputs.resolve()
    output=args.output.resolve()
    if not inputs.is_dir() or output.exists() or output.is_relative_to(inputs) or output.is_relative_to(ROOT):
        parser.error('Use the extracted input directory and a fresh output path outside both trees.')
    manifest=ROOT/'archive_sha256.json'
    entries=json.loads(manifest.read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory(prefix='bdg2-cofactor-replay-') as temporary:
        stage=Path(temporary)
        for relative,expected in entries.items():
            public_code=CODE/relative
            source=public_code if public_code.is_file() else (inputs/relative).resolve()
            if not public_code.is_file() and not source.is_relative_to(inputs):
                parser.error(f'Invalid input path: {relative}')
            if not source.is_file() or digest(source)!=expected:
                parser.error(f'Input file missing or different: {relative}')
            target=stage/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)
        shutil.copy2(manifest,stage/'SHA256SUMS.json')
        subprocess.run([sys.executable,'-I','-B',str(stage/'verify.py'),'--output',str(output)],
                       cwd=stage,check=True)


if __name__=='__main__':
    main()
