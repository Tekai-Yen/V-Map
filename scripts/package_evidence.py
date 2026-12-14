"""Explicit result/source allowlist; no models, videos, arrays, environments or logs."""
import hashlib
import io
import json
import tarfile
from pathlib import Path

from common import ROOT, atomic_json


def package():
    folder=Path('/tmp/tekai324_deer/deliverables')
    folder.mkdir(parents=True,exist_ok=True)
    allowed={'.json','.jsonl','.csv','.txt','.md','.pdf','.png'}
    files=[]
    for path in (ROOT/'results').rglob('*'):
        if not path.is_file() or path.suffix not in allowed:
            continue
        if path.name.endswith(('_pid.json','_status.json')) or path.name in {'launched.json','supervisor_jobs.json','evidence_archive.json'}:
            continue
        files.append(path)
    files.append(ROOT/'results/round2/round2_source.tar.gz')
    names=[str(p.relative_to(ROOT)) for p in files]
    assert len(names)==len(set(names))
    hashes={}
    target=folder/'research_evidence.tar.gz'
    temporary=target.with_suffix('.partial.gz')
    with tarfile.open(temporary,'w:gz') as archive:
        for path in files:
            # Hash the exact bytes added, not a separate earlier read: a
            # supplementary evaluator can still append traces during packaging.
            payload=path.read_bytes()
            if path.suffix=='.jsonl' and payload and not payload.endswith(b'\n'):
                payload=payload[:payload.rfind(b'\n')+1]
            name=str(path.relative_to(ROOT))
            hashes[name]=hashlib.sha256(payload).hexdigest()
            info=tarfile.TarInfo(name);info.size=len(payload)
            archive.addfile(info,io.BytesIO(payload))
        manifest=json.dumps({'files':hashes,'excludes':'Weights, media, frame arrays, environments, logs and process state. Source code/configs are inside results/round2/round2_source.tar.gz.',
                             'snapshot':'Each member is read exactly once; a live JSONL partial final write is excluded. Completion of supplementary studies is stated in their summary.json.'},indent=2).encode()
        info=tarfile.TarInfo('EVIDENCE_MANIFEST.json')
        info.size=len(manifest)
        archive.addfile(info,io.BytesIO(manifest))
    temporary.replace(target)
    with tarfile.open(target) as archive:
        assert set(archive.getnames())==set(hashes)|{'EVIDENCE_MANIFEST.json'}
        for name,digest in hashes.items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==digest
    result={'path':str(target),'bytes':target.stat().st_size,'files':len(files)+1,
            'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'verified_members':True,
            'source_archive_audit':'results/round2/source_archive_audit.json'}
    atomic_json(ROOT/'results/evidence_archive.json',result)
    return result


if __name__=='__main__':
    print(json.dumps(package()))
