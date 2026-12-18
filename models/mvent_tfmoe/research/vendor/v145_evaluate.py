"""Verified retrospective scores; window DCA does not establish treatment benefit."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,roc_auc_score,average_precision_score
from v145_integrity import verify_seal,align_identity,read_json,new_directory,write_json,seal
from v145_metrics import binary_report,four_report,process_reports,cluster_ci,ratio

def dca_bounds(y,known,risk,threshold):
    if not 0<threshold<1:raise ValueError("DCA threshold must be in (0,1)")
    y=np.asarray(y);known=np.asarray(known,bool);alarm=np.asarray(risk)>=threshold
    cost=threshold/(1-threshold)
    tp=int((alarm&known&(y==1)).sum())
    fp=int((alarm&known&(y==0)).sum())
    uncertain=int((alarm&~known).sum())
    n=len(y);k=int(known.sum())
    return {"threshold":threshold,"known_windows":k,"all_windows":n,
            "known_true_alarms":tp,"known_false_alarms":fp,"unknown_alarms":uncertain,
            "all_review_cost_units":int(alarm.sum()),
            "known_subset_net_benefit":(tp-cost*fp)/k if k else None,
            "all_issued_lower_bound":(tp-cost*(fp+uncertain))/n,
            "all_issued_upper_bound":(tp+uncertain-cost*fp)/n,
            "interpretation":"Outcome bounds, not confidence intervals; costs are hypothetical."}

def classification_counts(y,origin,pred,known):
    y=np.asarray(y);origin=np.asarray(origin);pred=np.asarray(pred);known=np.asarray(known,bool)
    c=known&(y!=origin)&(pred==y)
    f=known&(y==origin)&(pred!=origin)
    w=known&(y!=origin)&(pred!=origin)&(pred!=y)
    return {"C":int(c.sum()),"F":int(f.sum()),"W":int(w.sum()),
            "net_correct_vs_P0":int(c.sum()-f.sum()),
            "interpretation":"Prediction correctness differences, not measured clinical harm."}

def class_metrics(y,p,known):
    y=np.asarray(y)[known];p=np.asarray(p)[known];pred=p.argmax(1)
    cm=confusion_matrix(y,pred,labels=range(4))
    rows={}
    for k in range(4):
        pos=y==k;chosen=pred==k
        tp=int((pos&chosen).sum());fp=int((~pos&chosen).sum())
        fn=int((pos&~chosen).sum());tn=int((~pos&~chosen).sum())
        div=lambda a,b:float(a/b) if b else None
        rows[str(k)]={"n":int(pos.sum()),"sensitivity":div(tp,tp+fn),
                     "specificity":div(tn,tn+fp),"PPV":div(tp,tp+fp),"NPV":div(tn,tn+fn),
                     "F1":div(2*tp,2*tp+fp+fn),
                     "AUROC":float(roc_auc_score(pos,p[:,k])) if len(np.unique(pos))==2 else None,
                     "AP":float(average_precision_score(pos,p[:,k])) if pos.any() else None}
    return {"confusion":cm.tolist(),"classes":rows}

def event_alarm_accounting(table,alarm,predicted_destination=None):
    """All alarms pay review cost; each *first* event earns at most one detection.

    Reporting universe is the supplied frozen row set, not an optimized subset.
    Overlapping 24h horizons don't create multiple detected events. Exposure is
    the union of issuance stride intervals within the same physical unit.
    """
    if table.row_id.duplicated().any():raise ValueError("Duplicate issuance")
    alarm=np.asarray(alarm,bool)
    if len(alarm)!=len(table):raise ValueError("Alarm row count")
    known=table.firstdeparture24_mask.to_numpy(bool)
    positive=table.y_firstdeparture24.to_numpy(int)==1
    linked=table.first_event_id.notna().to_numpy()
    valid=positive&known&linked
    if np.any(valid&(table.first_event_time_min.to_numpy(float)<=table.cutoff_min.to_numpy(float))):
        raise ValueError("Alarm does not precede event")
    candidates=table.loc[valid&alarm].sort_values("cutoff_min")
    unique=candidates.drop_duplicates("first_event_id")
    correct_destination_count=None
    if predicted_destination is not None:
        dest=np.asarray(predicted_destination)
        if dest.shape!=alarm.shape or np.any(~np.isin(dest,range(4))):
            raise ValueError("Invalid predicted destination")
        same_dest=dest==table.first_event_destination.to_numpy(int)
        correct_destination_count=int(table.loc[valid&alarm&same_dest,"first_event_id"].nunique())
    denominator=table.loc[valid,"first_event_id"].nunique()
    exposure=0.
    grouping=[c for c in ('patient_key','episode_key','physical_unit_id') if c in table]
    for _,g in table.groupby(grouping):
        right=None
        for left in np.sort(g.cutoff_min.to_numpy(float)):
            end=left+480
            exposure+=max(0.,end-max(left,right)) if right is not None else 480.
            right=max(end,right) if right is not None else end
    return {"all_alarms":int(alarm.sum()),"unknown_outcome_alarms":int((alarm&~known).sum()),
            "known_negative_alarms":int((alarm&known&~positive).sum()),
            "positive_but_unlinked_alarms":int((alarm&known&positive&~linked).sum()),
            "unique_detected_first_events":int(len(unique)),"eligible_unique_first_events":int(denominator),
            "unique_correct_destination_events":correct_destination_count,
            "repeated_positive_alarms":int(len(candidates)-len(unique)),
            "unique_event_recall":float(len(unique)/denominator) if denominator else None,
            "all_issuance_stride_patient_days":float(exposure/1440),
            "alarms_per_issuance_stride_day":float(alarm.sum()/(exposure/1440)) if exposure else None,
            "exposure_limit":"Union of 8h issuance intervals, not proven continuous clinical observation time.",
            "action":"Prioritize review; no automated ventilation adjustment"}

def verified_predictions(folder,expected_seal,frame):
    folder=Path(folder)
    verify_seal(folder,"PREDICTION.SEAL.json",expected_seal,
                required=("predictions.parquet","RECEIPT.json"))
    table=align_identity(frame,pd.read_parquet(folder/"predictions.parquet"))
    p=table[[f"p_state{k}" for k in range(4)]].to_numpy(float)
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5):
        raise ValueError("Invalid probabilities")
    rawcols=[f'raw_p_state{k}' for k in range(4)]
    if not all(c in table for c in rawcols):raise ValueError('Missing before-calibration probabilities')
    raw=table[rawcols].to_numpy(float)
    if not np.isfinite(raw).all() or (raw<0).any() or not np.allclose(raw.sum(1),1,atol=1e-5):
        raise ValueError('Invalid before-calibration probabilities')
    return table

def paired_patient_accuracy_ci(y,origin,pred,known,patient,repeats=2000):
    known=np.asarray(known,bool)
    difference=((pred==y).astype(int)-(origin==y).astype(int))*known
    group=pd.DataFrame({"p":patient,"delta":difference,"n":known.astype(int)}).groupby("p").sum()
    group=group.loc[group.n>0]
    if not len(group):return None
    rng=np.random.default_rng(14508)
    delta=group.delta.to_numpy();count=group.n.to_numpy();values=[]
    for _ in range(repeats):
        ix=rng.integers(0,len(group),len(group))
        values.append(float(delta[ix].sum()/count[ix].sum()))
    return {"difference":float(delta.sum()/count.sum()),
            "CI95":np.quantile(values,[.025,.975]).tolist(),
            "resampling_unit":"patient","repeats":repeats}

def binary_metrics(y,risk,known):
    y=np.asarray(y)[known];risk=np.asarray(risk)[known]
    if not len(y):return {"n":0}
    return {"n":len(y),"positives":int(y.sum()),"prevalence":float(y.mean()),
            "AUROC":float(roc_auc_score(y,risk)) if len(np.unique(y))==2 else None,
            "AP":float(average_precision_score(y,risk)) if y.sum() else None,
            "Brier":float(np.mean((risk-y)**2))}

def run_score(args):
    from v145_targets import load,SOURCE_SEALS
    fit=Path(args.fit)
    verify_seal(fit,"FIT.SEAL.json",args.fit_seal)
    policy=read_json(fit/"THRESHOLDS.json")
    model_seal=policy["model_seal_sha256"]
    model_metadata=verify_seal(fit/"model","MODEL.SEAL.json",model_seal)
    from v145_train import verify_runtime_binding
    verify_runtime_binding(model_metadata)
    runtime_contract=read_json(Path(__file__).resolve().parents[1]/'EXECUTION_CONTRACT.json')
    if args.target_seal!=runtime_contract['path_target_seals'][args.database]:
        raise ValueError('Scoring targets do not match frozen runtime contract')
    receipt=read_json(Path(args.predictions)/"RECEIPT.json")
    context=read_json(fit/"RUN_CONTEXT.json")
    if receipt["model_seal_sha256"]!=model_seal or receipt["input_seal_sha256"]!=context["input_seal_sha256"]:
        raise ValueError("Prediction/model/input bindings differ")
    from v145_inputs import Inputs,INPUT_SEAL
    scoring_inputs=Inputs(args.inputs)
    if scoring_inputs.database!=args.database or receipt['input_seal_sha256']!=INPUT_SEAL:
        raise ValueError('Scoring input database/bundle differs')
    identity=pd.read_parquet(Path(args.targets)/"identity.parquet")
    # An outer fold may be a subset; allow only an exact subset, not duplicates.
    verify_seal(args.predictions,"PREDICTION.SEAL.json",args.prediction_seal)
    pred=pd.read_parquet(Path(args.predictions)/"predictions.parquet")
    role_rows=read_json(fit/"ROLES.json")
    if args.database=="mimic":
        if context["fold"]<0 or set(pred.row_id)!=set(role_rows["held"]):
            raise ValueError("Source performance must use exactly this fit's held patients")
    elif context["fold"]!=-1 or set(pred.row_id)!=set(scoring_inputs.frame.row_id):
        raise ValueError("External performance requires production fit and complete frozen input universe")
    if pred.row_id.duplicated().any() or not set(pred.row_id).issubset(identity.row_id):
        raise ValueError("Prediction universe")
    # Load the full target universe first and then select by verified row ID.
    targets=load(args.targets,identity,args.database,args.target_seal)
    index={r:i for i,r in enumerate(identity.row_id)}
    ix=np.array([index[r] for r in pred.row_id])
    sub=identity.iloc[ix].reset_index(drop=True)
    pred=verified_predictions(args.predictions,args.prediction_seal,sub)
    input_sub=scoring_inputs.frame.loc[scoring_inputs.frame.row_id.isin(sub.row_id)]
    align_identity(sub,input_sub)
    if not np.array_equal(pred.current_state.to_numpy(int),targets['origin'][ix]):raise ValueError('Prediction/target origin mismatch')
    for h in (8,16,24):
        for name in ('firstdeparture','return_completed','sustained4_completed'):
            v=pred[f'risk_{name}{h}'].to_numpy(float)
            if not np.isfinite(v).all() or np.any((v< -1e-8)|(v>1+1e-8)):raise ValueError('Invalid process probability')
            if h>8 and np.any(v+1e-8<pred[f'risk_{name}{h-8}']):raise ValueError('Cumulative risk decreases')
        destp=pred[[f'risk_firstdestination_state{k}_{h}' for k in range(4)]].to_numpy(float)
        if not np.isfinite(destp).all() or (destp< -1e-8).any() or not np.allclose(destp.sum(1),pred[f'risk_firstdeparture{h}'],atol=1e-8):
            raise ValueError('First-destination probabilities do not sum to first risk')
    verify_seal(args.legacy_targets,"TARGETS.SEAL.json",SOURCE_SEALS[args.database])
    legacy=pd.read_parquet(Path(args.legacy_targets)/"targets.parquet")
    legacy=align_identity(sub,legacy.loc[legacy.row_id.isin(sub.row_id)])
    p=pred[[f"p_state{k}" for k in range(4)]].to_numpy(float)
    y=targets["endpoint_y"][ix];m=targets["endpoint_eval_mask"][ix]
    origin=pred.current_state.to_numpy(int);guess=p.argmax(1)
    event_y=targets["first24_y"][ix];event_m=targets["first24_eval_mask"][ix]
    risk=pred.risk_firstdeparture24.to_numpy(float)
    if not np.isfinite(risk).all() or ((risk< -1e-8)|(risk>1+1e-8)).any():raise ValueError("Invalid risk")
    risk=np.clip(risk,0,1)
    four=class_metrics(y,p,m)
    four["accuracy"]=float((guess[m]==y[m]).mean()) if m.any() else None
    four["macro_F1"]=float(np.mean([v["F1"] or 0. for v in four["classes"].values()]))
    four["Brier"]=float(np.mean(np.sum((p[m]-np.eye(4)[y[m]])**2,1))) if m.any() else None
    report={"database":args.database,"rows":len(pred),
            "four_class":four,"P0_four_class":class_metrics(y,np.eye(4)[origin],m),
            "endpoint_transition":classification_counts(y,origin,guess,m),
            "paired_accuracy_patient_CI":paired_patient_accuracy_ci(y,origin,guess,m,pred.patient_key),
            "first_departure":binary_metrics(event_y,risk,event_m),
            "P0_first_departure":binary_metrics(event_y,np.zeros(len(pred)),event_m),
            "origin_strata":{},
            "window_DCA_and_unknown_bounds":[dca_bounds(event_y,event_m,risk,t) for t in (.01,.025,.05,.1,.2,.3)],
            "source_frozen_alarm_budgets":{},
            "limits":["DCA cost ratios are hypothetical; no treatment effect is estimated.",
                      "Legacy H24 evaluation labels include all original conflicts.",
                      "Event detection and correct event destination are separate."],
            "bindings":{"fit_seal":args.fit_seal,"prediction_seal":args.prediction_seal,
                        "path_target_seal":args.target_seal,"model_seal":model_seal}}
    repeats=getattr(args,'bootstrap',2000)
    report['four_class_comprehensive']=four_report(y,p,origin,m,pred.patient_key,repeats)
    report['P0_comprehensive']=four_report(y,np.eye(4)[origin],origin,m,pred.patient_key,repeats)
    report['endpoint_change_risk']=binary_report((y!=origin).astype(int),1-p[np.arange(len(p)),origin],m,pred.patient_key,repeats)
    report['process_evaluation']=process_reports(pred,targets,ix,legacy,repeats)
    report['endpoint_edges']={f'{a}_to_{b}':binary_report((y==b).astype(int),p[:,b],m&(origin==a),pred.patient_key,repeats)
                              for a in range(4) for b in range(4) if a!=b}
    report['observation_quality_strata']={}
    for name,take in {'all_direct_path':(targets['path_evidence_kind'][ix]==1).all(1),
                      'any_carried_path':(targets['path_evidence_kind'][ix]==2).any(1),
                      'any_unknown_path':(~targets['path_mask'][ix]).any(1)}.items():
        report['observation_quality_strata'][name]={'interpretation':'retrospective nonexclusive scoring strata; never model inputs',
            'endpoint':four_report(y,p,origin,m&take,pred.patient_key,0),
            'first24':binary_report(event_y,risk,event_m&take,pred.patient_key,0)}
    rawcols=[f'raw_p_state{k}' for k in range(4)]
    if all(k in pred for k in rawcols):report['four_class_before_calibration']=four_report(y,pred[rawcols].to_numpy(float),origin,m,pred.patient_key,0)
    report['limits']+=['Known-subset AUROC/AP are not censoring-adjusted or whole-cohort estimates.',
        'Direct/carried/unknown strata describe outcome observation quality, not clinical severity or true label error.',
        'No IPCW is claimed: intermittent missingness has not been shown independent.']
    first_dest=pred[[f"risk_firstdestination_state{k}_24" for k in range(4)]].to_numpy().argmax(1)
    for org in range(4):
        take=origin==org
        report["origin_strata"][str(org)]={
            "first_departure":binary_metrics(event_y,risk,event_m&take),
            "endpoint_transition":classification_counts(y,origin,guess,m&take),
            'four_class':four_report(y,p,origin,m&take,pred.patient_key,repeats)}
    for name,record in policy["first_event_thresholds"].items():
        a=risk>=record["threshold"]
        negative=event_m&(event_y==0)
        report["source_frozen_alarm_budgets"][name]={
            **record,"scoring_FPR":float(a[negative].mean()) if negative.any() else None,
            "scoring_sensitivity":float(a[event_m&(event_y==1)].mean()) if (event_m&(event_y==1)).any() else None,
            **event_alarm_accounting(legacy,a,first_dest)}
        positive=event_m&(event_y==1)
        report['source_frozen_alarm_budgets'][name]['patient_CI']=cluster_ci(pred.patient_key,
            lambda w:{'FPR':ratio(np.dot(w,a&negative),np.dot(w,negative)),
                      'sensitivity':ratio(np.dot(w,a&positive),np.dot(w,positive)),
                      'PPV_known':ratio(np.dot(w,a&positive),np.dot(w,a&event_m))},repeats)
    out=new_directory(args.output)
    write_json(out/"EVALUATION.json",report);seal(out,"EVALUATION.SEAL.json")
    return report

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    for name in ("fit","fit-seal","predictions","prediction-seal","targets","target-seal","legacy-targets","inputs","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--database",choices=("mimic","eicu"),required=True)
    p.add_argument('--bootstrap',type=int,default=2000)
    run_score(p.parse_args())
