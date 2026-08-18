#!/usr/bin/env python3
import csv, re, statistics, sys
from pathlib import Path
root=Path(sys.argv[1])
families={"copy":"api","graph-copy":"graph-copy","graph-uva":"graph-uva","uva-launch":"uva-launch"}
def parse(path):
 out={}
 for line in path.read_text(errors="replace").splitlines():
  if "api=" not in line or "bytes=" not in line: continue
  d=dict(re.findall(r"([A-Za-z_]+)=([^ ]+)",line))
  api=d["api"];n=int(d["bytes"]);ms=float(d.get("avg_call_ms",d.get("avg_ms")))
  gib=float(d.get("GiB_s",d.get("effective_GiB_s")))
  out.setdefault((api,n),[]).append((ms,gib,int(d.get("verified","1"))))
 return out
rows=[]
for family,prefix in families.items():
 sets={k:parse(root/f"{prefix}-{k}.out") for k in ("nohook","passthrough","protected")}
 for key in sorted(sets["nohook"],key=lambda x:(x[0],x[1])):
  vals=[]
  for mode in ("nohook","passthrough","protected"):
   v=sets[mode][key]; vals.append((statistics.median(x[0] for x in v),statistics.median(x[1] for x in v),min(x[2] for x in v),len(v)))
  n,p,h=vals
  rows.append([family,key[0],key[1],n[0],p[0],h[0],n[1],p[1],h[1],(p[0]/n[0]-1)*100,h[0]/n[0],min(n[2],p[2],h[2]),n[3]])
with (root/"summary.csv").open("w",newline="") as f:
 w=csv.writer(f);w.writerow(["family","api","bytes","nohook_ms","passthrough_ms","protected_ms","nohook_GiB_s","passthrough_GiB_s","protected_GiB_s","passthrough_overhead_pct","protected_slowdown_x","verified","samples"]);w.writerows(rows)
for r in rows:
 print("family=%s api=%s bytes=%d nohook_ms=%.6f pass_ms=%.6f protected_ms=%.6f nohook_GiB_s=%.3f pass_GiB_s=%.3f protected_GiB_s=%.3f pass_overhead_pct=%.1f protected_slowdown_x=%.2f verified=%d samples=%d"%tuple(r))
