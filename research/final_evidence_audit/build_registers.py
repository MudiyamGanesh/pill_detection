from pathlib import Path
import csv,json
R=Path(r"E:\wrkspc\PILL DETECTION"); O=R/"research"/"final_evidence_audit"
def j(p): return json.loads((R/p).read_text(encoding="utf-8-sig"))
def csvout(name, rows):
    with (O/name).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

# Source-backed summaries; all numerical entries retain their context and source.
metrics=[]
def add(n,v,e,d,s,m,c,h,src,ver,elig):
    metrics.append(dict(metric_name=n,value=v,experiment_id=e,dataset=d,split=s,model_checkpoint=m,configuration=c,hardware=h,source_artifact=str(R/src),verification_status=ver,manuscript_eligibility=elig))
def walk(obj):
    if isinstance(obj,dict):
        yield obj
        for v in obj.values(): yield from walk(v)
    elif isinstance(obj,list):
        for v in obj: yield from walk(v)
def keyvals(path, exp, dataset, split, model, config, hardware, status, elig):
    for obj in walk(j(path)):
        for k,v in obj.items():
            if isinstance(v,(int,float)) and not isinstance(v,bool):
                add(k,v,exp,dataset,split,model,config,hardware,path,status,elig)
keyvals("research/results/baseline_metrics.json","P2-EVAL","Medical Pills project","test (10 images)","20-epoch RT-DETR-L","conf .25 per report; 640","CPU; timing host not consistently stated","reported; detection metrics conflict","withhold conflicts")
keyvals("runs/detect/rt_detr_pills_colab_20ep/colab_evaluation_results.json","P2-COLAB","Medical Pills project","test (10 images)","RT-DETR-L 20ep, CF69FD3Aâ€¦F4D2B","640; packaged evaluation","Tesla T4 for timing","reported package; conflicts with research baseline","provisional only")
keyvals("research/results/ablation_results.json","P2-ABLATION","Medical Pills project","test per report","20-epoch RT-DETR-L","NMS/resolution summary","CPU reported; details incomplete","summary only; no generator/raw detections","not approved pending resolution")
keyvals("research/results/latency_benchmark.json","P2-LATENCY","Medical Pills project","test images; timing protocol stated in artifact","RT-DETR-L 20ep","640; 3 warmups/10 runs in CPU summary","CPU and T4 separate","summary only; raw samples absent","artifact-reported only")
keyvals("kaggle_evaluation_results.json","K-UNVERIFIED","Kaggle pills dataset (claimed)","test (claimed 754; count audit 100)","checkpoint unidentified","3 epochs, 640 per JSON","T4 per JSON","provenance chain incomplete","exclude pending verification")
keyvals("research/agent_3_robustness_system/counting_error_metrics.json","C5","COCO8","val (4 images; 17 objects)","COCO-pretrained RT-DETR-L","conf .25; greedy class-aware IoU .50","CPU","saved small-sample probe","exploratory only")
keyvals("research/agent_3_robustness_system/inference_consistency.json","C7","COCO8","val 4 images, repeated","COCO-pretrained RT-DETR-L","5 reps/image; rounded signature","CPU","saved result; signature precision only","exploratory only")
keyvals("research/agent_3_robustness_system/system_performance.json","C8","COCO8","val (4 images)","COCO-pretrained RT-DETR-L","conf .50; one pass; in-process timing","CPU; no GPU","reported four-image diagnostic","engineering diagnostic only")
with (R/"research/results/per_image_counts.csv").open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
errs=[int(x["signed_bias"]) for x in rows]; from math import sqrt
for n,v in [("images",len(rows)),("ground_truth_total",sum(int(x["ground_truth"]) for x in rows)),("prediction_total",sum(int(x["predicted"]) for x in rows)),("count_MAE",sum(abs(x) for x in errs)/len(errs)),("count_RMSE",sqrt(sum(x*x for x in errs)/len(errs))),("signed_bias",sum(errs)/len(errs)),("exact_count_rate",sum(x==0 for x in errs)/len(errs)),("within_one_rate",sum(abs(x)<=1 for x in errs)/len(errs))]:
    add(n,v,"P2-COUNT","Medical Pills project","test (10 images)","20-epoch RT-DETR-L","integer counts from saved per-image rows","n/a","research/results/per_image_counts.csv","recomputed from preserved rows","qualified pilot only")
csvout("MASTER_METRICS_REGISTER.csv",metrics)

D=[
("Exact count rate","Readiness 20%","per_image_counts.csv 0/10","Summary arithmetic error","0%","Correct to saved-row arithmetic"),
("Within-one rate","Readiness 50%","per_image_counts.csv 4/10","Summary arithmetic error","40%","Correct to saved-row arithmetic"),
("Exactly +2 count errors","Readiness 7/10","per_image_counts.csv 3/10","Summary count error","3/10","Correct to saved-row arithmetic"),
("20ep precision/recall/AP50/AP50:95","Colab .9833/.9926/.9933/.7988","Research baseline .8990/1/.9982/.7950","Raw predictions/evaluator settings absent","UNRESOLVED","Do not select either set"),
("AP75","Baseline .9665","Colab package omits AP75","No corroborating output","UNRESOLVED","Do not infer"),
("CPU latency","1290.22, 1330.57, 1347.41 ms","2389.34 ms","Contexts and timing protocols differ; samples absent","UNRESOLVED","Keep contexts separate; omit headline"),
("T4 latency SD","Package 2.5111ms","Readiness 1.95ms","Raw samples absent","UNRESOLVED","Artifact-reported only"),
("NMS AP50","JSON/CSV native .9982, NMS .9992","Readiness says all .9982","No generator/raw detections","UNRESOLVED","Withdraw NMS effect claim"),
("Resolution AP50:95","JSON/CSV .7893/.7966/.7892/.7258","Readiness/outline .7554/.7966/.7937/.7686","No source script/raw outputs","UNRESOLVED","Withdraw optimum claim"),
("Split correlation spread","Reported mean .7797 Â± .052","Recomputed mean .77978; sample SD .04793/pop SD .04547","Reported spread matches neither SD convention","UNRESOLVED spread","Report mean with method caveat or omit spread"),
("Root best.pt identity","20ep provenance CF69â€¦F4D2B","root best.pt 4636â€¦CFFA","Generic filename refers to different bytes","Root is not provenance-linked 20ep checkpoint","Identify checkpoint by SHA"),
("20ep checkpoint hash in readiness","Readiness cf69fd3a66b9â€¦","Actual CF69FD3A5F2Fâ€¦F4D2B","Incorrect/stale transcription","Actual 20ep SHA in provenance","Use actual artifact hash"),
("Dataset manifest hash in readiness","Readiness 94c653â€¦","Current manifest 8C49CF51â€¦","Incorrect/stale transcription","Actual manifest hash 8C49CF51â€¦","Correct hash"),
("C8 confidence threshold","Runner/report .50","Nested metadata .25","Stale nested metadata",".50","Use runner argument; note metadata defect"),
("C7 repeatability","Report says bit-stable","Rounded signatures compared","Precision-limited comparison","Identical at signature precision","Do not say bitwise deterministic"),
("Kaggle metrics provenance","Kaggle JSON metrics","No checkpoint hash/raw output/split manifest","Missing provenance chain","UNRESOLVED","Exclude from project claims")]
csvout("DISCREPANCY_REGISTER.csv",[dict(metric=a,source_a=b,source_b=c,root_cause=d,verified_value=e,resolution=f) for a,b,c,d,e,f in D])

