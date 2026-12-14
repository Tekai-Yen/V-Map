"""Verify the archive itself by hashes and meaningful CPU contracts after extraction."""
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from common import ROOT, atomic_json


def verify():
    out = ROOT / 'results/round2'
    archive = out / 'round2_source.tar.gz'
    destination = Path(tempfile.mkdtemp(prefix='source_audit_', dir='/tmp/tekai324_deer'))
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        assert len(names) == len(set(names))
        assert all(not n.startswith('/') and '..' not in Path(n).parts and
                   not n.endswith(('.mp4','.safetensors','.npz','.pyc')) for n in names)
        tar.extractall(destination, filter='data')
    hashes = json.loads((out / 'final_source_hashes.json').read_text())
    assert set(hashes) == set(names)
    assert all(hashlib.sha256((destination/name).read_bytes()).hexdigest() == digest for name,digest in hashes.items())
    compiled=subprocess.run([sys.executable,'-m','compileall','-q','scripts','tests'],cwd=destination,capture_output=True,text=True,timeout=120)
    assert compiled.returncode==0,compiled.stdout+compiled.stderr
    result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-q'],
                            cwd=destination, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    report = {'passed': True, 'files': len(names), 'archive_bytes': archive.stat().st_size,
              'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
              'extracted_test_exit': result.returncode, 'test_output': result.stdout + result.stderr,
              'extracted_compile_exit': compiled.returncode,
              'extracted_to': str(destination)}
    atomic_json(out / 'source_archive_audit.json', report)
    return report


if __name__ == '__main__':
    print(json.dumps(verify()))
