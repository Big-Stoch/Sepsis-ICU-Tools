"""Outcome-only full paths. This module must never be imported by prediction.

Original H24 evaluation/training labels remain immutable. The approved endpoint
uses the left limit at T with direct-route rules; the old hourly reconstruction
may include evidence exactly at T and six-hour carry. On a conflict, withhold
only the reconstructed terminal path observation, not the approved endpoint.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from v145_integrity import (sha, verify_seal, new_directory, write_json, seal,
                           align_identity, IDENTITY)

HORIZON = 24
SOURCE_SEALS = {
    "mimic": "ba1d6a9d0a6a1f0378defc4885dc653b53a1e011d1e5fa7703b6869f8709bafe",
    "eicu": "a321b3990e3682762c1b0c898b803280312b7a73c1357012f64548a4afea99be",
}

def reconstruct(frame, segments, links, table, provenance=None):
    table = align_identity(frame, table)
    n = len(frame)
    index = {str(r): i for i, r in enumerate(frame.row_id)}
    states = np.full((n, 32), -1, np.int8)
    covered = np.zeros((n, 32), bool)
    # Quality is available per segment, not per hour. Never invent exact native
    # measurement times from an aggregate number of direct/carried hours.
    quality = np.zeros((n, 32), np.uint8)  # 0 unknown,1 all direct,2 all carried,3 mixed
    for seg in segments.itertuples(index=False):
        if str(seg.row_id) not in index:
            raise ValueError("Foreign segment")
        i = index[str(seg.row_id)]
        for c in ("patient_key", "episode_key", "physical_unit_id", "cutoff_min"):
            if str(getattr(seg, c)) != str(frame.iloc[i][c]):
                # Numeric clocks may serialize as int/float.
                if c != "cutoff_min" or float(getattr(seg,c)) != float(frame.iloc[i][c]):
                    raise ValueError("Segment identity: " + c)
        a = (float(seg.start_min) - float(seg.cutoff_min)) / 60
        b = (float(seg.end_min) - float(seg.cutoff_min)) / 60
        lo, hi = int(round(a)), int(round(b))
        if abs(a-lo)>1e-7 or abs(b-hi)>1e-7 or not 0<=lo<hi<=32:
            raise ValueError("Non-hourly/out-of-range segment")
        if covered[i,lo:hi].any() or int(seg.state) not in (-1,0,1,2,3):
            raise ValueError("Overlap/invalid state")
        if bool(seg.known) != (int(seg.state)>=0):
            raise ValueError("Known flag disagrees")
        states[i,lo:hi] = int(seg.state)
        covered[i,lo:hi] = True
        if seg.state>=0:
            direct, carried = int(seg.direct_observed_hours), int(seg.carried_hours)
            if direct+carried != hi-lo:
                raise ValueError("Segment provenance does not partition known hours")
            quality[i,lo:hi] = 1 if direct==hi-lo else (2 if carried==hi-lo else 3)
    if not covered.all():
        raise ValueError("Storage path gap (clinical unknown must be explicit -1)")
    origin = frame.current_state.to_numpy(np.int64)
    consistent = table.v143_origin_consistent.to_numpy(bool)
    proven = np.zeros((n,24),bool)
    for e in links.itertuples(index=False):
        i = index.get(str(e.row_id))
        if i is None:
            raise ValueError("Foreign event")
        for c in ("patient_key","episode_key","physical_unit_id"):
            if str(getattr(e,c)) != str(frame.iloc[i][c]):
                raise ValueError("Event identity: "+c)
        h = int(e.hour_after_landmark)
        if not 1<=h<=32 or float(e.onset_min)!=float(frame.iloc[i].cutoff_min)+h*60:
            raise ValueError("Event clock")
        previous = int(table.v143_retrospective_origin.iloc[i]) if h==1 else int(states[i,h-2])
        if previous!=int(e.origin) or states[i,h-1]!=int(e.destination) or previous==int(e.destination):
            raise ValueError("Event/path mismatch")
        if not (bool(e.direct_observed_entry) or bool(e.native_event_entry)):
            raise ValueError("Unproven event in event registry")
        if h<=24:
            if proven[i,h-1]:
                raise ValueError("Multiple events assigned to one hourly cell")
            proven[i,h-1] = True
    path = states[:,:24]
    path_mask = (path>=0)&consistent[:,None]
    # A state observation after a missing interval is usable for occupancy
    # likelihood, but cannot locate a transition or prove uninterrupted dwell.
    previous = np.concatenate((origin[:,None],path[:,:-1]),1)
    adjacency = (path>=0)&(previous>=0)&consistent[:,None]
    verified_edge = adjacency&((path==previous)|proven)
    dwell_lower = np.zeros((n,24),np.int16)
    dwell_censored = np.ones((n,24),bool)
    for h in range(1,24):
        same = adjacency[:,h]&(path[:,h]==previous[:,h])
        dwell_lower[:,h] = np.where(same,dwell_lower[:,h-1]+1,0)
        dwell_censored[:,h] = np.where(same,dwell_censored[:,h-1],~proven[:,h])
    dwell_censored[:,0] = ~proven[:,0]  # no future-derived estimate of initial age
    for h in range(1,24):
        same = adjacency[:,h]&(path[:,h]==previous[:,h])
        dwell_censored[:,h] = np.where(same,dwell_censored[:,h-1],~proven[:,h])
    first_y = np.zeros((n,24),np.int64)
    first_mask = np.zeros((n,24),bool)
    prefix = table.observed_prefix_hours.to_numpy(int)
    first_h = table.first_event_hour.to_numpy(int)
    dest = table.first_event_destination.to_numpy(int)
    for h in range(1,25):
        at_risk = consistent&(prefix>=h)&((first_h<1)|(first_h>=h))
        first_mask[:,h-1] = at_risk
        hit = at_risk&(first_h==h)
        first_y[hit,h-1] = dest[hit]+1
        if np.any(hit&(~proven[:,h-1]|(path[:,h-1]!=dest))):
            raise ValueError("First-event/path disagreement")
    old_y = table.y4.to_numpy(np.int64)
    old_mask = table.endpoint_mask.to_numpy(bool)
    if np.any(old_mask&~np.isin(old_y,[0,1,2,3])):
        raise ValueError("Invalid known endpoint")
    conflict = old_mask&(path[:,23]>=0)&(old_y!=path[:,23])
    endpoint_train_mask = old_mask.copy()
    # Keep the protected, approved primary endpoint operator authoritative.
    # Preserve raw states, but do not teach two incompatible final states.
    path_mask[conflict,23] = False
    verified_edge[conflict,23] = False
    first_mask[conflict,23] = False
    # Preserve first-event uncertainty: do not turn after-gap discoveries into
    # a known first-departure timestamp, even though path likelihood uses them.
    # Positive events become known on completion; negatives require a complete
    # observed prefix. Never resurrect a quarantined terminal transition.
    complete = path_mask.all(1)
    return_y = np.zeros(n,np.int8)
    sustained_y = np.zeros(n,np.int8)
    departed = np.zeros(n,bool)
    run = np.zeros(n,int)
    return_path=np.zeros((n,24),np.int8)
    sustained_path=np.zeros((n,24),np.int8)
    for h in range(24):
        departure = proven[:,h]&verified_edge[:,h]&path_mask[:,h]&(previous[:,h]==origin)&(path[:,h]!=origin)
        returned = proven[:,h]&verified_edge[:,h]&path_mask[:,h]&(path[:,h]==origin)&departed
        return_y |= returned
        departed |= departure
        run = np.where(path_mask[:,h]&(path[:,h]!=origin),
                       np.where((h>0)&(path[:,h]==previous[:,h]),run+1,1),0)
        sustained_y |= run>=5  # five hourly samples span four hours
        return_path[:,h]=return_y
        sustained_path[:,h]=sustained_y
    prefix_complete=np.logical_and.accumulate(path_mask,axis=1)
    return_known=consistent[:,None]&((return_path==1)|prefix_complete)
    sustained_known=consistent[:,None]&((sustained_path==1)|prefix_complete)
    if provenance is None:
        exact_quality=quality[:,:24].copy()
        # Mixed segments remain UNRESOLVED, not guessed native observations.
        freshness=np.full((n,24),-1.,np.float32)
        freshness[exact_quality==1]=0
    else:
        if not np.array_equal(provenance['row_id'],frame.row_id.to_numpy(str)):
            raise ValueError('Hourly provenance row identity')
        if not np.array_equal(provenance['state'][:,:24],path):
            raise ValueError('Hourly provenance changes frozen reconstructed path')
        exact_quality=provenance['quality'][:,:24].copy()
        freshness=provenance['hours_since_direct'][:,:24].copy()
        if np.any(~np.isin(exact_quality,[0,1,2])):
            raise ValueError('Raw replay must resolve every provenance hour')
    arrays = dict(row_id=frame.row_id.to_numpy(str), origin=origin,
                  path_state=path.copy(), path_mask=path_mask,
                  path_quality=quality[:,:24], path_evidence_kind=exact_quality,
                  hours_since_direct=freshness, path_direct_mask=path_mask&(exact_quality==1),
                  transition_proven=proven,
                  edge_mask=verified_edge, dwell_lower=dwell_lower,
                  dwell_left_censored=dwell_censored,
                  endpoint_y=old_y, endpoint_eval_mask=old_mask,
                  endpoint_train_mask=endpoint_train_mask,
                  endpoint_path_conflict=conflict, origin_consistent=consistent,
                  joint_mask=endpoint_train_mask&path_mask[:,23],
                  first_y=first_y, first_mask=first_mask,
                  first24_y=table.y_firstdeparture24.to_numpy(np.int8),
                  first24_eval_mask=table.firstdeparture24_mask.to_numpy(bool),
                  return_completed24_y=return_y,
                  return_completed24_mask=return_known[:,-1],
                  sustained4_completed24_y=sustained_y,
                  sustained4_completed24_mask=sustained_known[:,-1],
                  return_completed_path_y=return_path,return_completed_path_mask=return_known,
                  sustained4_completed_path_y=sustained_path,sustained4_completed_path_mask=sustained_known)
    for horizon in (8,16,24):
        # Keep approved first-event estimands unchanged, including their masks.
        yn=f'y_firstdeparture{horizon}';mn=f'firstdeparture{horizon}_mask'
        if yn in table and mn in table:
            arrays[f'first{horizon}_y']=table[yn].to_numpy(np.int8)
            arrays[f'first{horizon}_eval_mask']=table[mn].to_numpy(bool)
    # A conflict remains visible in the audit/evaluation; it is NOT recoded.
    cases = table.loc[conflict,list(IDENTITY)+["y4","endpoint_mask","v143_origin_consistent"]].copy()
    cases["path_h24_state"] = path[conflict,23]
    cases["resolution"] = "retain approved endpoint; withhold reconstructed final-hour observation only"
    counts = {
        "rows":n,"patients":int(frame.patient_key.nunique()),
        "endpoint_eval":int(old_mask.sum()),"endpoint_train":int(endpoint_train_mask.sum()),
        "endpoint_conflicts_quarantined":int(conflict.sum()),
        "withheld_terminal_path_observations":int((conflict&consistent).sum()),
        "origin_inconsistent_paths_masked":int((~consistent).sum()),
        "path_observed_hours":int(path_mask.sum()),
        "direct_supervision_hours":int(arrays['path_direct_mask'].sum()),
        "exact_provenance_replayed":provenance is not None,
        "unresolved_mixed_hours":int(((exact_quality==3)&path_mask).sum()),
        "return_positive_preserved_before_later_unknown":int(((return_y==1)&~complete&return_known[:,-1]).sum()),
        "sustained_positive_preserved_before_later_unknown":int(((sustained_y==1)&~complete&sustained_known[:,-1]).sum()),
        "path_rows":int(path_mask.any(1).sum()),
        "rows_with_multiple_verified_events24":int((proven.sum(1)>1).sum()),
        "first_risk_hours":int(first_mask.sum()),
        "unknown_hours_not_filled":int((path<0).sum()),
        "adjacent_unverified_changes":int((adjacency&(path!=previous)&~proven).sum()),
        "quality_legend":{"0":"unknown","1":"all direct segment","2":"all carried segment","3":"mixed segment; exact native hour unavailable"},
        "conflict_policy":"Same predeclared rule in both databases; no label overwrite, no entire-patient removal.",
        "informative_missingness":"Masking does not make informative censoring ignorable.",
    }
    return arrays,cases,counts

def build(source, frame_path, output, database, provenance_root=None):
    source = Path(source)
    verify_seal(source,"TARGETS.SEAL.json",SOURCE_SEALS[database],
                required=("targets.parquet","segments.parquet","row_events.parquet"))
    frame = pd.read_parquet(frame_path)
    provenance=None
    if provenance_root is not None:
        from v145_provenance import replay_provenance
        provenance=replay_provenance(provenance_root,database,frame,pd.read_parquet(source/'segments.parquet'))
    arrays,cases,counts = reconstruct(frame,pd.read_parquet(source/"segments.parquet"),
                                    pd.read_parquet(source/"row_events.parquet"),
                                    pd.read_parquet(source/"targets.parquet"),provenance)
    out = new_directory(output)
    np.savez_compressed(out/"path_targets.npz",**arrays)
    if provenance is not None:
        np.savez_compressed(out/'hourly_provenance.npz',**provenance)
    frame[list(IDENTITY)].to_parquet(out/"identity.parquet",index=False)
    cases.to_parquet(out/"LABEL_CONFLICTS.parquet",index=False)
    counts.update(database=database, frame_sha256=sha(frame_path),
                  source_seal_sha256=sha(source/"TARGETS.SEAL.json"),
                  role="training" if database=="mimic" else "scoring_only",
                  builder_sha256=sha(__file__))
    if provenance_root is not None:
        counts['raw_provenance_manifest_sha256']=sha(Path(provenance_root)/'RAW_PROVENANCE.SEAL.json')
    write_json(out/"LABEL_REPORT.json",counts)
    seal(out,"PATH_TARGETS.SEAL.json",{"database":database,"role":counts["role"]})
    return counts

def load(path, frame, database, expected_seal):
    root=Path(path)
    verify_seal(root,"PATH_TARGETS.SEAL.json",expected_seal,
                required=("identity.parquet","path_targets.npz","LABEL_REPORT.json"))
    report=__import__("json").loads((root/"LABEL_REPORT.json").read_text())
    if report["database"]!=database:
        raise ValueError("Target role mismatch")
    identity=pd.read_parquet(root/"identity.parquet")
    align_identity(frame,identity)
    with np.load(root/"path_targets.npz",allow_pickle=False) as z:
        result={k:z[k] for k in z.files}
    # Reject permutation rather than silently assigning different arrays.
    if not np.array_equal(result["row_id"],frame.row_id.to_numpy(str)):
        raise ValueError("Target arrays/frame order mismatch")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True);p.add_argument("--frame",required=True)
    p.add_argument("--output",required=True);p.add_argument("--database",choices=SOURCE_SEALS,required=True)
    p.add_argument('--provenance-root',required=True)
    a=p.parse_args()
    print(build(a.source,a.frame,a.output,a.database,a.provenance_root))
