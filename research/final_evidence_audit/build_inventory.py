"""Create a read-only SHA-256 inventory of research/evidence artifacts."""
from pathlib import Path
from datetime import datetime
import csv, hashlib, json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research" / "final_evidence_audit"
SKIP = {OUT.resolve()}
roots = [ROOT / "research", ROOT / "dataset_manifest.json", ROOT / "evaluation_results.json",
         ROOT / "evaluation_metrics.csv", ROOT / "kaggle_evaluation_results.json",
         ROOT / "best.pt", ROOT / "hf_space_backend" / "best.pt",
         ROOT / "runs" / "detect" / "rt_detr_pills_colab_20ep",
         ROOT / "runs" / "detect" / "training_logs" / "rt_detr_pills",
         ROOT / "training_logs", ROOT / "rtdetr-l.pt"]
files = set()
for item in roots:
    if item.is_file(): files.add(item.resolve())
    elif item.is_dir(): files.update(p.resolve() for p in item.rglob("*") if p.is_file() and not any(x == p.resolve() or x in p.resolve().parents for x in SKIP))
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest().upper()
records=[]
for p in sorted(files, key=lambda x:str(x).casefold()):
    try:
        st=p.stat(); digest=sha(p)
        records.append({"absolute_path":str(p),"size_bytes":st.st_size,"modified_local":datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds"),"sha256":digest,"basename":p.name,"classification":"source artifact; inspect report for raw/processed/summary/placeholder classification"})
    except OSError as e:
        records.append({"absolute_path":str(p),"size_bytes":"","modified_local":"","sha256":"","basename":p.name,"classification":"unreadable: "+str(e)})
bybase={}; byhash={}
for r in records:
    bybase.setdefault(r["basename"].casefold(),[]).append(r)
    if r["sha256"]: byhash.setdefault(r["sha256"],[]).append(r)
for r in records:
    r["duplicate_basename_count"]=len(bybase[r["basename"].casefold()])
    r["duplicate_hash_count"]=len(byhash.get(r["sha256"],[])) if r["sha256"] else 0
with (OUT/"ARTIFACT_INVENTORY.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(records[0].keys()));w.writeheader();w.writerows(records)
print(json.dumps({"count":len(records),"research_files":sum(str(ROOT/"research") in x["absolute_path"] for x in records),"duplicate_basenames":sum(len(v)>1 for v in bybase.values()),"duplicate_hash_groups":sum(len(v)>1 for v in byhash.values())},indent=2))

