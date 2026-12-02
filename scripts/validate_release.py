"""Offline release integrity and accidental-disclosure checks; standard library only."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from flag_haystack.__main__ import cmd_verify

PINNED={
    'v4':'8e74c8d4248423857ccc60cb1dc603ffdc2e661abdbb14dcea3f41645b0b9950',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distributed_files():
    for path in sorted(ROOT.rglob('*')):
        relative=path.relative_to(ROOT)
        if any(part in ('.git','__pycache__','outputs','build','dist') or part.startswith('.venv') for part in relative.parts):
            continue
        if relative.parts[:2]==('data','prose'):
            continue
        if path.is_symlink():
            raise ValueError(f'release symlink not allowed: {relative}')
        if path.is_file() and relative.as_posix()!='SHA256SUMS':
            yield path


def validate(check_checksums=True):
    report=cmd_verify(argparse.Namespace(prose_dir=None))
    for split,digest in PINNED.items():
        assert sha(ROOT/'data'/split/'cases.jsonl')==digest, f'{split} changed'
    # Filenames only are reported on a match; potential secret values are not echoed.
    patterns=[
        re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
        re.compile(r'\b(?:hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,})\b'),
        re.compile(r'/(?:workspace|aita_data|root|home)/'),
        re.compile('aita'+'_dayi|ssh'+'-skill|KVCache'+'-Factory'),
        re.compile(r'\b(?:10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+|192\.168\.\d+\.\d+)\b'),
    ]
    files=list(distributed_files())
    violations=[]
    for path in files:
        text=path.read_text(encoding='utf-8')
        if any(pattern.search(text) for pattern in patterns):
            violations.append(path.relative_to(ROOT).as_posix())
    assert not violations, 'possible disclosure in: '+', '.join(violations)
    spec=importlib.util.spec_from_file_location('release_results',ROOT/'results/rebuild.py')
    results=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(results)
    runs=results.rebuild(check=True)
    if check_checksums:
        expected={}
        for line in (ROOT/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            assert name not in expected, 'duplicate checksum path'
            expected[name]=digest
        actual={path.relative_to(ROOT).as_posix():sha(path) for path in files}
        assert expected==actual, 'release inventory/checksum mismatch'
    return {'status':'PASS','distributed_files':len(files),'reference_runs':runs,
            'cases_per_reference_run':512,'frozen_split_hashes':PINNED,
            'prose_excluded_from_inventory':True,'core_verification':report['status']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-checksums',action='store_true',help='Validate content, then intentionally refresh the release inventory')
    args=parser.parse_args()
    try:
        report=validate(check_checksums=not args.write_checksums)
        if args.write_checksums:
            (ROOT/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in distributed_files()))
        print(json.dumps(report,indent=2))
    except (AssertionError,ValueError,OSError) as error:
        print(str(error),file=sys.stderr)
        raise SystemExit(1)
