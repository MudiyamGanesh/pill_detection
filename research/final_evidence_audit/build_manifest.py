from pathlib import Path
import csv,hashlib,json,datetime
root=Path(r'E:\\wrkspc\\PILL DETECTION'); out=root/'research'/'final_evidence_audit'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest().upper()
with (out/'ARTIFACT_INVENTORY.csv').open(encoding='utf-8-sig',newline='') as f: inv=list(csv.DictReader(f))
created=[]
for p in sorted(out.iterdir()):
 if p.is_file() and p.name!='AUDIT_MANIFEST.json':created.append({'path':str(p.resolve()),'sha256':sha(p),'size_bytes':p.stat().st_size})
manifest={'audit_timestamp_local':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'workspace':str(root),'scope':'Read-only evidence audit; no training, pill inference, application, checkpoint, or source evidence modifications.','source_artifact_count':len(inv),'source_artifacts':[{'path':x['absolute_path'],'size_bytes':x['size_bytes'],'modified_local':x['modified_local'],'sha256':x['sha256']} for x in inv],'new_files_at_manifest_generation':created,'checks_performed':['workspace/research inventory with SHA-256, sizes, timestamps, duplicate names and hashes','dataset manifest split/box arithmetic and similarity report arithmetic','saved per-image count metric recomputation','checkpoint and dataset manifest hash reconciliation','cross-file AP, count, latency, NMS and resolution discrepancy review','Agent 2 status/artifact inspection','Agent 3 configuration, matching, sample size and output consistency inspection','claim separation by dataset/model/condition'],'issue_status':{'1_dataset_independence':'RESOLVED: not independent; original image pixels missing','2_agent3_sample_size':'RESOLVED: four images and 17 objects; synthetic findings narrowly scoped','3_dataset_checkpoint_mismatch':'RESOLVED: contexts separated and provenance mapped','4_agent2_blocked':'RESOLVED: B1-B8 BLOCKED; no metrics','5_numerical_consistency':'PARTIAL: count arithmetic resolved; AP/latency/ablation conflicts unresolved','6_claim_boundaries':'RESOLVED: documented in claim matrix/limitations'},'quality_gate':{'original_source_artifacts_modified':False,'original_dataset_present':False,'agent2_blocked_experiments_claimed_completed':False,'agent3_separated_from_project_pill_model':True,'synthetic_robustness_labeled':True,'unresolved_items_documented':True,'ready_for_literature_research_and_cautious_scoping':True,'ready_for_definitive_quantitative_manuscript':False}}
(out/'AUDIT_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
