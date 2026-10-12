"""One bounded certificate call in an isolated CPU process."""
import argparse, resource, time, traceback
from pathlib import Path
from fractions import Fraction as F
from phase6b_common import read, dump, stream_of
from phase6a_methods import load_model, bound
from phase6b_oracles import MulticlassLinearOracle

def execute(out,method,row,epsilon,destination):
    out=Path(out);c=read(out/'configuration.json');r=read(out/'panel.json')[row];s=stream_of(r,c)
    # Cap process address space, not just a work estimate. Includes the interpreter.
    memory=c['worker_memory_mib']*1024*1024
    resource.setrlimit(resource.RLIMIT_AS,(memory,memory))
    start=time.perf_counter()
    try:
        if method in ['count_linear','temporal_linear']:
            oracle=MulticlassLinearOracle(read(out/f'models/{method}.json'))
            minimum=oracle.minimum(s,epsilon,r['label'])
            result=dict(status='complete',exact_box_margin=str(minimum),certified=minimum>F(c['guard']),exact_linear_minimum=True)
        else:result=bound(method,load_model(out/'models/snn.json'),s,epsilon,r['label'],c)
    except MemoryError:result=dict(status='memory_limit',certified=False)
    except Exception as exc:result=dict(status='worker_error',certified=False,error=repr(exc),traceback=traceback.format_exc())
    result.update(seconds=time.perf_counter()-start,process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    dump(destination,result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--method',required=True);p.add_argument('--row',type=int,required=True);p.add_argument('--epsilon',type=int,required=True);p.add_argument('--destination',required=True);a=p.parse_args();execute(a.output,a.method,a.row,a.epsilon,a.destination)
