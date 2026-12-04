"""Package existing project artifacts; never train, rescore or edit frozen files."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ('configs', 'data/raw', 'data/processed', 'docs', 'notebooks',
           'report', 'results', 'scripts', 'slides', 'src', 'tests')
ROOT_FILES = ('.gitignore', '.gitattributes', 'README.md', 'TODO.md',
              'Ecommerce_Project_TODO.md', 'requirements.in',
              'requirements-audit.lock.txt', 'requirements-experiments-python.lock.txt',
              'UPLOAD_GUIDE.txt')
MANIFEST = 'package_manifest.json'
EXCLUDED_PARTS = {'__pycache__', 'node_modules', '.ipynb_checkpoints',
                  '.pytest_cache', '.mypy_cache', '.ruff_cache', '.git',
                  '.venv', '.venv-audit', '.venv-model', 'build', '_delivery'}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


def resolve(name):
    relative = PurePosixPath(name.replace('\\', '/'))
    if relative.is_absolute() or '..' in relative.parts or ':' in str(relative):
        raise RuntimeError(f'Unsafe artifact path: {name}')
    path = ROOT.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(ROOT.resolve()) or path.is_symlink():
        raise RuntimeError(f'Artifact leaves project or is a symlink: {name}')
    if not path.is_file():
        raise RuntimeError(f'Missing artifact: {name}')
    return path


def verify_records(records, prefix='', key='path'):
    for row in records:
        name = prefix + row[key]
        path = resolve(name)
        if digest(path) != row['sha256']:
            raise RuntimeError(f'SHA-256 mismatch: {name}')
        size = row.get('size_bytes', row.get('bytes'))
        if size is not None and path.stat().st_size != size:
            raise RuntimeError(f'Size mismatch: {name}')


def same_hash(name, expected):
    if digest(resolve(name)) != expected:
        raise RuntimeError(f'Provenance link mismatch: {name}')


def verify_frozen():
    specs = (
        ('data/raw/source_metadata.json', 'data/raw/', 'name'),
        ('data/processed/prepared_manifest.json', 'data/processed/', 'name'),
        ('results/experiments/experiment_manifest.json', '', 'path'),
        ('results/models/final_evaluation_lock.json', '', 'path'),
        ('results/tables/final_test/evaluation_receipt.json', '', 'path'),
        ('results/final_delivery_manifest.json', '', 'path'),
    )
    checks = []
    for name, prefix, key in specs:
        records = read(name)['files']
        verify_records(records, prefix, key)
        checks.append({'manifest': name, 'records_verified': len(records)})
    prepared = read(specs[1][0])
    experiment = read(specs[2][0])
    receipt = read(specs[4][0])
    delivery = read(specs[5][0])
    same_hash('data/raw/Online Retail.xlsx', prepared['raw_sha256'])
    same_hash('configs/cleaning_policy.json', prepared['policy_sha256'])
    same_hash('data/raw/Online Retail.xlsx', experiment['raw_sha256'])
    same_hash(specs[1][0], experiment['prepared_manifest_sha256'])
    same_hash('configs/experiment_protocol.json', experiment['protocol_sha256'])
    same_hash(specs[3][0], receipt['freeze_lock_sha256'])
    same_hash(specs[4][0], delivery['final_test_receipt_sha256'])
    if receipt['summary']['test_scored'] is not True or delivery['test_scored'] is not True:
        raise RuntimeError('Saved final-test receipt is not complete.')
    if receipt['summary']['models_refitted'] is not False:
        raise RuntimeError('Unexpected refitting recorded in the final-test receipt.')
    with zipfile.ZipFile(resolve('data/raw/online_retail.zip')) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Raw archive CRC verification failed.')
        with archive.open('Online Retail.xlsx') as stream:
            workbook_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        same_hash('data/raw/Online Retail.xlsx', workbook_hash)
    return checks


def included(path):
    parts = path.relative_to(ROOT).parts
    return (not any(p in EXCLUDED_PARTS for p in parts)
            and not any(p.startswith('.venv') for p in parts)
            and not path.name.startswith('~$')
            and path.suffix.lower() not in {'.pyc', '.pyo', '.tmp', '.temp', '.bak', '.class'}
            and not path.name.endswith('.tmp.json'))


def inventory():
    paths = [resolve(name) for name in ROOT_FILES]
    for folder in FOLDERS:
        for path in (ROOT / folder).rglob('*'):
            if path.is_file() and included(path):
                resolve(path.relative_to(ROOT).as_posix())
                paths.append(path)
    records = []
    for path in sorted(set(paths)):
        size = path.stat().st_size
        if size > 25 * 1024 ** 2:
            raise RuntimeError(f'File exceeds the 25 MiB browser-upload target: {path}')
        records.append({'path': path.relative_to(ROOT).as_posix(),
                        'size_bytes': size, 'sha256': digest(path)})
    return records


def verify_package():
    checks = verify_frozen()
    manifest = read(MANIFEST)
    verify_records(manifest['files'])
    return {'action': 'verified_existing_files_without_rescoring',
            'package_files_verified': len(manifest['files']), 'frozen_manifests': checks}


def package():
    checks = verify_frozen()
    records = inventory()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = ROOT / '_delivery'
    output.mkdir(exist_ok=True)
    archive_path = output / f'weka-online-retail-repository-{stamp}.zip'
    if archive_path.exists():
        raise RuntimeError(f'Delivery already exists: {archive_path}')
    manifest = {
        'schema_version': 1, 'purpose': 'repository packaging of existing artifacts',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'results_regenerated': False, 'frozen_manifests_verified': checks,
        'dataset_license': 'CC BY 4.0',
        'dataset_citation': read('data/raw/source_metadata.json')['citation'],
        'git_metadata_present': (ROOT / '.git').exists(),
        'notes': [
            'Original manifests, lock, receipt and all scientific artifacts preserved byte for byte.',
            'Historical experiment_manifest final_test_scored=false is preserved; final receipt records completed testing.',
            'External WEKA JAR hash is historical provenance; no WEKA binary is bundled or verified here.',
            'This inventory excludes itself to avoid a circular hash.',
            'Virtual environments, build, caches, temporary files and _delivery are excluded.',
        ],
        'file_count': len(records),
        'total_bytes_excluding_this_manifest': sum(r['size_bytes'] for r in records),
        'files': records,
    }
    (ROOT / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    all_records = records + [{'path': MANIFEST, 'sha256': digest(ROOT / MANIFEST)}]
    with zipfile.ZipFile(archive_path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for row in all_records:
            archive.write(resolve(row['path']), row['path'])
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Delivery ZIP CRC verification failed.')
        names = archive.namelist()
        if len(names) != len(all_records) or set(names) != {r['path'] for r in all_records}:
            raise RuntimeError('ZIP entry inventory mismatch.')
        for row in all_records:
            with archive.open(row['path']) as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != row['sha256']:
                raise RuntimeError(f'ZIP byte mismatch: {row["path"]}')
    # Also catches any source file changing while packaging was in progress.
    verify_package()
    archive_hash = digest(archive_path)
    checksum = archive_path.with_suffix('.zip.sha256')
    checksum.write_text(f'{archive_hash}  {archive_path.name}\n', encoding='ascii')
    return {'action': 'packaged_existing_artifacts_without_rescoring',
            'zip': str(archive_path), 'zip_sha256': archive_hash,
            'zip_bytes': archive_path.stat().st_size, 'zip_entries': len(all_records),
            'manifest': str(ROOT / MANIFEST), 'frozen_manifests': checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true', help='Only read and verify; no output files written.')
    args = parser.parse_args()
    try:
        print(json.dumps(verify_package() if args.verify_only else package(), indent=2))
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as error:
        print(f'Packaging stopped: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
