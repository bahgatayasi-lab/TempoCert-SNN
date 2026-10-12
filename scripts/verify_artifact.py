"""Verify saved integrity and key evidence; this does not rerun experiments."""
from pathlib import Path
import hashlib,json,zipfile,sys
ROOT=Path(__file__).resolve().parents[1]
def require(value,message):
    if not value: raise RuntimeError(message)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check_manifest(p):
    rows=json.loads(p.read_text())
    for name,expected in rows.items():
        target=(p.parent/name).resolve()
        require(target.is_relative_to(p.parent.resolve()),f'Unsafe manifest path: {name}')
        require(target.is_file(),f'Missing file: {target}')
        require(digest(target)==expected,f'Hash mismatch: {target}')
    return len(rows)
def main():
    total=check_manifest(ROOT/'ARTIFACT_SHA256.json')
    manifests=list((ROOT/'experiments').rglob('SOURCE_SHA256.json'))
    source_checks=sum(check_manifest(p) for p in manifests)
    archives=list((ROOT/'evidence').rglob('*.zip'))
    for p in archives:
        with zipfile.ZipFile(p) as z:require(z.testzip() is None,f'CRC failure: {p}')
    with zipfile.ZipFile(ROOT/'evidence/original_runs/fresh.zip') as z:
        f=json.loads(z.read('results/confirmation_summary.json'))
    require(f['full_exact_coverage'] and f['validity_checks_passed'],'Incomplete or invalid original confirmation')
    require([f['methods'][k]['certificates'] for k in ('box','transport','R0','R1','R2')]==[5,6,10,10,13],'Unexpected certificate counts')
    require(f['exact_schedules']==4353 and f['lp_calls']==704 and f['invalid_bounds']==0,'Unexpected confirmation audit totals')
    with zipfile.ZipFile(ROOT/'evidence/Historical_Training_Results.zip') as z:
        s=json.loads(z.read('summary.json'))
        require(len(s['arms'])==3 and all(v['certified_epsilon1']==0 and v['panel_n']==20 for v in s['arms'].values()),'SHD negative outcome changed')
        require(sum(n.endswith('last_checkpoint.pt') for n in z.namelist())==3,'Missing final checkpoints')
    for p in (ROOT/'notebooks').glob('*.ipynb'):
        n=json.loads(p.read_text());require(all(not c.get('outputs') for c in n['cells']),'Release notebook has execution outputs')
    print(json.dumps({'status':'passed','artifact_files':total,'source_manifests':len(manifests),'source_entries_checked':source_checks,'evidence_zip_crc_checks':len(archives),'training_checkpoints':3,'scope':'Saved integrity and selected numerical evidence only; not independent proof or retraining'},indent=2))
if __name__=='__main__':
    try:main()
    except Exception as e:print(f'Artifact validation FAILED: {e}',file=sys.stderr);raise SystemExit(1)
