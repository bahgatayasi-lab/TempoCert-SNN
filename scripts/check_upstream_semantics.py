"""Fetch pinned author code and run two unmodified forward-component checks.
This is a semantics audit, not an end-to-end S-CROWN benchmark.
The third-party implementation is downloaded at runtime, not redistributed.
"""
from pathlib import Path
import argparse,urllib.request,hashlib,json,sys,importlib
COMMIT='26fc1a8297bf5a06c89a379964cb9797968d48f0'
EXPECTED={'snn_fire.py': '7e03561d23d457c774e9af8c0a28ba2bb87395aaf7b00973080e2f9d7e665a6b', 'snn_bound_layers.py': 'e5704f74767b46543d7e4dae6a52d9945440972c0c36259ffc6b4ca6701a6747'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--source-dir',type=Path);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
 src=a.source_dir.resolve() if a.source_dir else out/'upstream_download'
 if not a.source_dir:
  src.mkdir()
  for n in EXPECTED:
   url=f'https://raw.githubusercontent.com/liangling76/certify_snn/{COMMIT}/{n}'
   with urllib.request.urlopen(url,timeout=60) as r:(src/n).write_bytes(r.read())
 for n,h in EXPECTED.items():
  if hashlib.sha256((src/n).read_bytes()).hexdigest()!=h:raise RuntimeError('Upstream hash mismatch: '+n)
 sys.path.insert(0,str(src));import torch
 fire=importlib.import_module('snn_fire');layers=importlib.import_module('snn_bound_layers')
 equality=float(fire.fire_func(torch.tensor([0.25],dtype=torch.float64))[0]);assert equality==0
 x=[torch.tensor([[v]],dtype=torch.float64) for v in [0.375,0.3125]+[0.0]*8]
 m,s=layers.BoundMemUpdate().forward(torch.nn.Identity(),x)
 hard=[int(v.item()) for v in s];u=0.;previous=0;soft=[];mem=[]
 for v in [0.375,0.3125]+[0.0]*8:
  u=.25*u+v-.25*previous;previous=int(u>=.25);soft.append(previous);mem.append(u)
 assert hard[:2]==[1,1] and soft[:2]==[1,0]
 report={'status':'passed','upstream_commit':COMMIT,'upstream_repository':'https://github.com/liangling76/certify_snn','source_sha256':EXPECTED,'torch':torch.__version__,'unmodified_components':['FireFunc.forward','BoundMemUpdate.forward'],'upstream_threshold_equality_spike':equality,'tempocert_threshold_equality_spike':1,'reset_witness_inputs':[.375,.3125]+[0.]*8,'upstream_spikes':hard,'tempocert_spikes':soft,'upstream_membranes':[float(v.item()) for v in m],'tempocert_membranes':mem,'full_SCROWN_certification_run':False,'upstream_backsubstitution_requires_cuda':True,'conclusion':'The native upstream model differs in threshold equality and reset recurrence. Its certificates cannot be substituted for those of the frozen TempoCert model without a verified adaptation.'}
 (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
