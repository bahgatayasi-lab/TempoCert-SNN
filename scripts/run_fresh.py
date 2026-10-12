"""Run the original frozen workflow once; retain failures and incomplete runs."""
from pathlib import Path
import argparse,subprocess,sys,json
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve()
    if out.exists():p.error('Output already exists; choose a new path to preserve prior evidence.')
    out.parent.mkdir(parents=True,exist_ok=True)
    source=ROOT/'experiments/fresh/TempoCert_SNN_Fresh_Confirmation/run_confirmation.py'
    code=subprocess.call([sys.executable,str(source),'--output',str(out),'--context','public_repository_replay'])
    summary=out/'confirmation_summary.json'
    if code or not summary.exists():raise SystemExit(code or 1)
    s=json.loads(summary.read_text())
    print('Replay only: zero additional independent models; retain all outcomes.')
    if not all(s.get(k) for k in ('stages_passed','full_exact_coverage','validity_checks_passed')):
        print('Incomplete or failed validation. Evidence retained at',out);raise SystemExit(2)
    print('Completed. Utility screen:',s.get('utility_screen_passed'))
if __name__=='__main__':main()
