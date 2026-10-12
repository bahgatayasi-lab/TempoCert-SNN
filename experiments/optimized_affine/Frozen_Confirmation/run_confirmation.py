"""One bounded confirmation; preserve unsuccessful and incomplete outcomes."""
import sys,os,json,time,subprocess,argparse,hashlib,platform
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def run(out,context):
    out=Path(out);out.mkdir(exist_ok=True);cfg=read(ROOT/'confirmation_protocol.json');start=time.monotonic();stages=[];deadline=start+cfg['workflow_parent_ceiling_seconds']
    env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(ROOT/'Verifier/scripts'),str(ROOT/'Verifier/src')])
    def stage(label,args,cap):
        left=deadline-time.monotonic();log=out/(label+'.log');begin=time.monotonic();status='not_started_budget';code=None
        if left>0:
            with log.open('w') as stream:
                try:
                    p=subprocess.run([sys.executable,*map(str,args)],env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=min(left,cap));code=p.returncode;status='passed' if code==0 else 'failed'
                except subprocess.TimeoutExpired:status='timeout'
        stages.append(dict(stage=label,status=status,returncode=code,parent_seconds=time.monotonic()-begin,parent_cap_seconds=cap))
        dump(out/'stages.json',stages);print(label,status,flush=True)
        return status=='passed'
    steps=[('affine_controls',[ROOT/'validate_controls.py','--output',out/'controls'],cfg['controls_parent_seconds']),
           ('lp_producer',[ROOT/'Verifier/scripts/run_count_obbt.py','--output',out/'lp'],cfg['lp_parent_seconds']),
           ('lp_audit',[ROOT/'Verifier/scripts/check_count_obbt.py','--output',out/'lp'],cfg['lp_audit_parent_seconds']),
           ('affine_producer',[ROOT/'scrown_adapter.py','run','--output',out/'adapter'],cfg['affine_parent_seconds']),
           ('affine_audit',[ROOT/'scrown_adapter.py','audit','--output',out/'adapter','--lp',out/'lp'],cfg['affine_audit_parent_seconds'])]
    okay=True
    for name,args,cap in steps:
        if not stage(name,args,cap):okay=False;break
    summary=dict(status='INCONCLUSIVE_STAGE_FAILURE',stages_passed=okay,expected_cases=32,new_constructed_models=32,external_replication=False,training=False,publication_ready=False,parameter_tuning=False,workflow_parent_seconds=time.monotonic()-start)
    if okay:
        lp=read(out/'lp/summary.json');audit=read(out/'lp/audit.json');a=read(out/'adapter/audit.json');controls=read(out/'controls/controls.json')
        complete=lp['exact_completed']==32 and a['recorded_cases']==32
        valid=audit['status']==a['status']==controls['status']=='passed' and audit['invalid_bounds']==a['invalid_bounds']==0
        utility=complete and valid and lp['completion_rate']>=cfg['minimum_lp_completion'] and lp['R2_vs_R1_gap_reduction']>=cfg['minimum_R2_vs_R1_gap_reduction'] and lp['R2_vs_R1_additional_certificates']>=cfg['minimum_R2_vs_R1_additional_certificates']
        summary.update(status='FRESH_CONFIRMATION_UTILITY_PASS' if utility else 'FRESH_CONFIRMATION_UTILITY_NOT_CONFIRMED' if complete and valid else 'INCONCLUSIVE_INCOMPLETE_OR_CHECK_FAILURE',full_exact_coverage=complete,validity_checks_passed=valid,utility_screen_passed=utility,exact_robust=lp['exact_strictly_robust'],methods=a['methods'],R2_vs_R1_gap_reduction=lp['R2_vs_R1_gap_reduction'],R2_vs_R1_additional_certificates=lp['R2_vs_R1_additional_certificates'],lp_completion_rate=lp['completion_rate'],lp_calls=audit['attempted_lp_calls'],lp_fallbacks=audit['fallbacks'],exact_schedules=audit['exact_schedules'],controls_schedules=controls['control_schedules'],invalid_bounds=audit['invalid_bounds']+a['invalid_bounds'])
    dump(out/'confirmation_summary.json',summary)
    dump(out/'execution.json',dict(context=context,python=platform.python_version(),source_manifest_sha256=hashlib.sha256((ROOT/'SOURCE_SHA256.json').read_bytes()).hexdigest(),cases_sha256=hashlib.sha256((ROOT/'Verifier/frozen_inputs/frozen_cases.json').read_bytes()).hexdigest(),external_replication=False,fresh_at_first_local_measurement=True,later_runs_reproduce_same_cases=True,workflow_parent_seconds=time.monotonic()-start))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--context',required=True);a=p.parse_args();run(a.output,a.context)
