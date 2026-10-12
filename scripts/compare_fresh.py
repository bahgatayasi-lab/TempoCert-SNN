"""Compare the replay to original Colab outcomes; never compare wall times."""
from pathlib import Path
import argparse,json,zipfile,math,sys
ROOT=Path(__file__).resolve().parents[1]
def compare(run):
    actual=json.loads((run/'confirmation_summary.json').read_text())
    with zipfile.ZipFile(ROOT/'evidence/original_runs/fresh.zip') as z:expected=json.loads(z.read('results/confirmation_summary.json'))
    errors=[]
    for k in ['stages_passed','full_exact_coverage','validity_checks_passed','exact_robust','lp_calls','lp_fallbacks','exact_schedules','invalid_bounds','R2_vs_R1_additional_certificates']:
        if actual.get(k)!=expected[k]:errors.append(k)
    for arm,row in expected['methods'].items():
        other=actual.get('methods',{}).get(arm,{})
        if other.get('certificates')!=row['certificates']:errors.append(arm+'.certificates')
        gap=other.get('mean_true_gap')
        if gap is None or not math.isclose(gap,row['mean_true_gap'],rel_tol=1e-9,abs_tol=1e-10):errors.append(arm+'.mean_true_gap')
    result={'status':'matched' if not errors else 'different','mismatches':errors,'gap_relative_tolerance':1e-9,'gap_absolute_tolerance':1e-10,'wall_times_compared':False,'additional_independent_models':0}
    print(json.dumps(result,indent=2));return 1 if errors else 0
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);a=p.parse_args();sys.exit(compare(a.run))
