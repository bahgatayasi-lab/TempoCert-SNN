"""Single bounded paired replay. Do not rerun or tune after outcome inspection."""
from pathlib import Path
import argparse,sys,subprocess,json,time,platform
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);stages=[]
steps=[('envelope_controls',[ROOT/'check_envelopes.py'],30),('frozen_baselines',[ROOT/'Frozen_Confirmation/run_confirmation.py','--output',out/'reference','--context','optimized_affine_matched_replay'],700),('optimized_producer',[ROOT/'optimized_adapter.py','run','--output',out/'optimized'],630),('optimized_audit',[ROOT/'optimized_adapter.py','audit','--output',out/'optimized','--reference',out/'reference'],260)]
okay=True
for name,args,limit in steps:
 start=time.monotonic()
 with (out/(name+'.log')).open('w') as log:
  try:r=subprocess.run([sys.executable,*map(str,args)],stdout=log,stderr=subprocess.STDOUT,timeout=limit);status='passed' if r.returncode==0 else 'failed'
  except subprocess.TimeoutExpired:status='timeout'
 stages.append({'stage':name,'status':status,'seconds':time.monotonic()-start,'ceiling_seconds':limit});(out/'stages.json').write_text(json.dumps(stages,indent=2)+'\n');print(name,status,flush=True)
 if status!='passed':okay=False;break
report={'status':'completed' if okay else 'incomplete','stages':stages,'python':platform.python_version(),'numpy':__import__('numpy').__version__,'scipy':__import__('scipy').__version__,'new_independent_models':0,'full_published_SCROWN':False}
(out/'execution.json').write_text(json.dumps(report,indent=2)+'\n')
if okay:print((out/'optimized/summary.json').read_text())
sys.exit(0 if okay else 2)
