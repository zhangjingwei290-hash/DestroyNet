"""Non-neural paths and atomic receipts for the two authorized baseline campaigns."""
from pathlib import Path
import os,json,hashlib,time,sys
ROOT=Path(__file__).resolve().parent
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'repo'))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,d):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
 def cv(x):
  if hasattr(x,'tolist'):return x.tolist()
  if hasattr(x,'item'):return x.item()
  raise TypeError(type(x).__name__)
 temp=p.with_name(p.name+f'.{os.getpid()}.tmp');temp.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=cv),encoding='utf-8');os.replace(temp,p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def source_manifest_path():
 effective=ROOT/'EFFECTIVE_SOURCE_MANIFEST.json'
 return effective if effective.exists() else ROOT/'SOURCE_MANIFEST.json'
def check_lock():
 for rel,digest in read(source_manifest_path()).items():
  if sha(ROOT/rel)!=digest:raise RuntimeError('Source lock mismatch '+rel)
def identity():
 import psutil
 p=psutil.Process();return dict(pid=p.pid,created=p.create_time(),ppid=p.ppid(),cmd=p.cmdline(),affinity=p.cpu_affinity(),time=time.time())
def header(iid,seed):return read(ROOT/'references/headers'/f'{iid}_seed{seed}.json')
def paths(method,iid,seed,smoke=False):
 out=ROOT/('technical_smoke' if smoke else 'evaluation')/method
 return out/'raw'/f'{iid}_seed{seed}_{method}.json',out/'compact'/f'{iid}_seed{seed}_{method}.json'
