"""Independent vectorized attention oracle on a deterministic finite fixture."""
import csv,io,json,subprocess,platform
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
d,n=16,257
i=np.arange(n*d)
k=((i*73%251-125)/32).astype(np.float32).reshape(n,d)
v=((i*41%239-119)/64).astype(np.float32).reshape(n,d)
q=((np.arange(d)*19%31-15)/16).astype(np.float64)
def quant(x):
    scale=np.max(np.abs(x),axis=1,keepdims=True)/np.float32(127)
    scale=np.where(scale==0,np.float32(1),scale)
    r=x/scale
    # Rust round: halfway away from zero.
    codes=np.copysign(np.floor(np.abs(r).astype(float)+.5),r).clip(-127,127)
    return codes*scale.astype(float)
def attention(k,v):
    s=k[13:249].astype(float)@q/np.sqrt(d)
    w=np.exp(s-s.max());return w@v[13:249].astype(float)/w.sum()
raw=subprocess.check_output(["cargo","run","--offline","--release","--bin","oracle_fixture"],cwd=ROOT,text=True)
rows=list(csv.DictReader(io.StringIO(raw)))
report={"schema":1,"numpy":np.__version__,"python":platform.python_version(),"dimension":d,"rows":n,"range":[13,249],"errors":{}}
for name,a,b in [("dense",k,v),("int8",quant(k),quant(v))]:
    subset=[r for r in rows if r["kind"]==name]
    assert [int(r["index"]) for r in subset]==list(range(d))
    actual=np.array([float(r["value"]) for r in subset])
    expected=attention(a,b)
    err=float(np.max(np.abs(actual-expected)))
    assert err<1e-12,(name,err)
    report["errors"][name]=err
(ROOT/"docs/numpy-verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2))
