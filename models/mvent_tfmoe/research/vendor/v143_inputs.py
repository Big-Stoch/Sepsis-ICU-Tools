"""V143 target-free, portable V142 input adapter and source identity audit.

Building is CPU-only and never opens a target/outcome table. Original releases
are immutable. torch is imported only by Inputs.batch(), not by the builder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

COMMON = ['spo2','rr','fio2','peep','heart_rate','map','sbp','dbp','arterial_abg_ph','paco2','pao2','bicarbonate','oxygen_flow','lactate']
COMMON_MAIN = ['fio2','peep','map','arterial_abg_ph','paco2','pao2','bicarbonate','oxygen_flow','lactate']
MONITOR = ['heart_rate','rr','spo2','sbp','dbp']
LAB9 = ['wbc','hemoglobin','platelets','creatinine','sodium','potassium','glucose','bilirubin_total','temperature_c']
CONSCIOUS = ['rass','gcs_eye','gcs_motor','gcs_verbal']
LAB25 = ['rbc','hematocrit','mcv','mch','mchc','rdw','bun','chloride','bicarbonate','calcium_total','ionized_calcium_mmol_l','magnesium','phosphate','albumin','total_protein','alt','ast','alk_phos','bilirubin_direct','pt_sec','inr_ratio','ptt_sec','fibrinogen','glucose_serum','glucose_bedside']
QUARANTINE = {'ionized_calcium_mmol_l','total_protein','bilirubin_direct','fibrinogen'}
LAB_MAIN = [x for x in LAB25 if x not in QUARANTINE]
BINARY = {'vaso8':['vaso_any','norepinephrine','epinephrine','phenylephrine','vasopressin','dopamine','dobutamine','milrinone'], 'sed7':['sed_any','propofol','benzodiazepine','dexmedetomidine','opioid','ketamine','other_sedative'], 'nmb4':['nmb_any','cisatracurium','rocuronium','vecuronium_atracurium'], 'context7':['rrt_recorded','rrt_crrt','rrt_ihd','rrt_pd','rrt_uf','tracheostomy_context','airway_type_context']}
NUMERIC_NAMES = [f'{g}__{n}' for g, names in [('monitor5',MONITOR),('common14',COMMON_MAIN),('lab9',LAB9),('conscious4',CONSCIOUS),('lab_ext25',LAB_MAIN)] for n in names]
BINARY_NAMES = [f'{g}__{n}' for g, names in BINARY.items() for n in names]
IDENTITY = ['row_id','patient_key','episode_key','physical_unit_id','cutoff_min']
FRAME_COLUMNS = IDENTITY + ['outer_fold','offset_h','current_state','horizon_h','physical_start_min']
SEQUENCE_LAYOUT = {'numeric_value':[0,48], 'numeric_present':[48,96], 'numeric_fresh':[96,144], 'numeric_bin_recency':[144,192], 'numeric_fresh_count8':[192,240], 'binary_active':[240,266], 'support_value':[266,286], 'support_present':[286,306], 'relative_time':[306,307], 'support_active_hour':[307,308]}
NUMERIC_GROUPS = {'monitor5':[0,5], 'common14':[5,14], 'lab9':[14,23], 'conscious4':[23,27], 'lab_ext21':[27,48]}
RAW_ARRAYS = ['numeric_values','numeric_mask','numeric_age','binary_active','background','support20','support_active','support_summary66','event_tokens','event_active','action_tokens','action_active','dwell']


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, obj):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def equal_values(actual, expected, label):
    if not np.allclose(np.asarray(actual,float),np.asarray(expected,float),rtol=2e-5,atol=2e-5,equal_nan=True):
        raise ValueError('Value/row linkage failure: '+label)


class SourceAudit:
    def __init__(self):
        self.files = {}
        self.checks = []

    def pin(self,path):
        path=Path(path)
        key=str(path.resolve())
        if key not in self.files:
            self.files[key]={'bytes':path.stat().st_size,'sha256':sha(path)}
        return self.files[key]['sha256']

    def parquet(self,path):
        self.pin(path)
        return pd.read_parquet(path)

    def array(self,path):
        self.pin(path)
        return np.load(path,mmap_mode='r',allow_pickle=False)

    def verify_seal(self,folder,allow_stale_context=False):
        seal=Path(folder)/'SOURCE_ONLY.SEAL.json'
        self.pin(seal)
        for member,digest in read_json(seal)['files'].items():
            actual=self.pin(Path(folder)/member)
            if actual!=digest:
                approved={
                    'CONTEXT_TARGET_FREE.parquet':('c1a251aaa68cee7f2ae94f530c1266788e14d40b425971bc372cbfd8e09323f8','e0ab9b4a45ed62cd842cd2ef0025659c3ada3567c9104d70844bc3fe1fa1e1bd'),
                    'FEATURE_COVERAGE.csv':('3f69ff71b7260abb45e3646c26f8364efcd0a93d6c38533143e6852bd1608a50','197307d519cef5c2fba7823614ae7f5a2017e91e208717121fa9d7e0b1596977')}
                if not (allow_stale_context and approved.get(member)==(digest,actual)):
                    raise ValueError('Historical source seal mismatch: '+str(Path(folder)/member))
                self.checks.append({'check':'historical_source_seal','path':str(Path(folder)/member),'status':'STALE_LEGACY_CONTEXT_DIGEST','expected':digest,'actual':actual,'resolution':'Require exact replay of current raw context to independently pinned V142 processed background. Original seal remains unchanged.'})
        self.checks.append({'check':'historical_source_seal_scope','path':str(seal),'status':'CHECKED_WITH_EXPLICIT_CONTEXT_EXCEPTION' if allow_stale_context else 'PASS'})

    def identity(self,frame,other,label,require=IDENTITY):
        if len(frame)!=len(other):
            raise ValueError('Identity length mismatch: '+label)
        for k in require:
            if k not in other:
                raise ValueError('Missing identity column '+label+':'+k)
            if k=='cutoff_min':
                if not np.array_equal(frame[k].to_numpy(float),other[k].to_numpy(float)):
                    raise ValueError('Cutoff/order mismatch: '+label)
            elif not frame[k].astype(str).reset_index(drop=True).equals(other[k].astype(str).reset_index(drop=True)):
                raise ValueError('Identity/order mismatch: '+label+':'+k)
        self.checks.append({'check':'row_identity','source':label,'columns':list(require),'rows':len(frame),'status':'PASS'})


def audit_lab_summary(audit,frame,folder):
    """Bind formerly unsealed lab arrays to their identity-bearing source summary."""
    summary=audit.parquet(folder/'LAB_EXT_SUMMARY_TARGET_FREE.parquet')
    audit.identity(frame,summary,'v137_summary',IDENTITY+['current_state'])
    v=audit.array(folder/'lab_ext25_values.npy')
    m=audit.array(folder/'lab_ext25_mask.npy').astype(bool)
    age=audit.array(folder/'lab_ext25_age.npy')
    for j,name in enumerate(LAB25):
        for w in (6,24,72):
            mm=m[:,-w:,j]
            vv=np.where(mm,v[:,-w:,j],np.nan)
            finite=np.isfinite(vv)
            lastidx=w-1-np.argmax(finite[:,::-1],axis=1)
            last=vv[np.arange(len(frame)),lastidx]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                candidates={'observed':mm.any(1).astype(float),'last':last,'min':np.nanmin(vv,1),'max':np.nanmax(vv,1)}
            for metric,values in candidates.items():
                equal_values(values,summary[f'labext_{name}_{metric}{w}h'],f'v137 {name} {metric}{w}')
        ix=71-np.argmax(m[:,::-1,j],axis=1)
        lastage=np.where(m[:,:,j].any(1),age[np.arange(len(frame)),ix,j],np.nan)
        equal_values(lastage,summary[f'labext_{name}_age_last_h_capped72'],f'v137 {name} age')
    audit.checks.append({'check':'v137_arrays_replay_identity_bearing_summary','features':25,'metrics_per_feature':13,'rows':len(frame),'status':'PASS','limit':'Fresh content pin plus summary replay; original V137 seal had no member hashes.'})


def observed_dwell(support,active,frame):
    """Observed same-state suffix lower bound, never pretend a 72h trace is exact onset."""
    known=np.isfinite(support[:,:,:4]).all(2)&(support[:,:,4]>.5)&active.astype(bool)
    state=np.argmax(np.nan_to_num(support[:,:,:4],nan=-1),2)
    origin=frame.current_state.to_numpy(int)
    if not np.all(known[:,-1]) or not np.array_equal(state[:,-1],origin):
        raise ValueError('Current support state mismatch')
    matches=known&(state==origin[:,None])
    suffix=np.cumprod(matches[:,::-1],axis=1).sum(1).astype(int)
    before=71-suffix
    observed_transition=(before>=0)&known[np.arange(len(frame)),np.maximum(before,0)]
    lower=np.maximum(suffix-1,0).astype(np.float32)
    unitage=(frame.cutoff_min.to_numpy(float)-frame.physical_start_min.to_numpy(float))/60
    if (unitage<0).any(): raise ValueError('Negative unit age')
    return np.stack((np.log1p(lower),np.log1p(unitage),~observed_transition),1).astype(np.float32)


def build(project,output,pin_path):
    project=Path(project).resolve(); output=Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    q=project/'data/latest_queues'
    v142=q/'v142_preprocessing_binary_switch_repaired_20261007_r1'
    pin=read_json(pin_path)
    pinseal=read_json(Path(pin_path).with_name('V142_CONTENT_PIN.SEAL.json'))
    if sha(pin_path)!=pinseal['sha256']: raise ValueError('V142 content pin seal changed')
    for member,record in pin['members'].items():
        f=v142/Path(member.replace('\\','/'))
        if f.stat().st_size!=record['bytes'] or sha(f)!=record['sha256']: raise ValueError('V142 content changed: '+member)
    output.mkdir(parents=True)
    report={'status':'BUILDING','labels_opened':False,'databases':{}}
    context_order=None
    for db in ('mimic','eicu'):
        print(json.dumps({'stage':'source_audit','database':db}),flush=True)
        audit=SourceAudit()
        base=q/'v120_8h_landmark_24h_20261003/inputs_targetfree72_r1'/db
        v133=q/'v133_background_context_20261005_r3'/db
        v134=q/'v134_monitor_vaso_20261006_r1'/db
        v135=q/('v135_safe_aligned_features_20261006_r3_mimic' if db=='mimic' else 'v135_safe_aligned_features_20261006_r4_eicu')/db
        v137=q/'v137_audited_lab_ext_20261006_r2'/db
        action=q/'v132/releases_r1/targetfree'/('mimic_source_only' if db=='mimic' else 'eicu_targetfree_only')
        for folder in (base,v134,v135,action): audit.verify_seal(folder)
        audit.verify_seal(v133,allow_stale_context=(db=='eicu'))
        frame=audit.parquet(base/'FRAME_TARGET_FREE.parquet')
        if frame.row_id.duplicated().any() or frame.groupby('patient_key').outer_fold.nunique().max()!=1: raise ValueError('Duplicate row or patient-fold overlap')
        if not frame.support_input_envelope_ok.all() or not frame.numeric_input_envelope_ok.all(): raise ValueError('Input envelope')
        if not frame.current_state.isin(range(4)).all() or not frame.horizon_h.eq(24).all(): raise ValueError('State/horizon')
        if not (frame.outer_fold.isin(range(5)).all() if db=='mimic' else frame.outer_fold.eq(-1).all()): raise ValueError('Database roles')
        audit.identity(frame,audit.parquet(v142/db/'ROW_INDEX.parquet'),'v142_row',IDENTITY+['outer_fold','offset_h','current_state','horizon_h'])
        for name,folder in (('v133',v133),('v134',v134),('v135',v135)):
            proof=audit.parquet(folder/'ROW_CLOCK_PROOF.parquet')
            if 'physical_unit_id' not in proof and 'patientunitstayid' in proof: proof=proof.rename(columns={'patientunitstayid':'physical_unit_id'})
            audit.identity(frame,proof,name+'_clock')
        audit.identity(frame,audit.parquet(action/'ROW_IDENTITY_TARGET_FREE.parquet'),'v132_actions',IDENTITY+['outer_fold','offset_h','current_state'])
        audit_lab_summary(audit,frame,v137)
        n=len(frame); dest=output/db; dest.mkdir()
        frame[FRAME_COLUMNS].to_parquet(dest/'frame.parquet',index=False)
        specs=[(v134,'monitor5',MONITOR,MONITOR),(base,'common14',COMMON,COMMON_MAIN),(base,'lab9',LAB9,LAB9),(v135,'conscious4',CONSCIOUS,CONSCIOUS),(v137,'lab_ext25',LAB25,LAB_MAIN)]
        for suffix,dtype in [('values','float32'),('mask','uint8'),('age','float32')]:
            result=np.lib.format.open_memmap(dest/f'numeric_{suffix}.npy',mode='w+',dtype=dtype,shape=(n,72,48))
            pos=0
            for folder,prefix,order,selected in specs:
                source=audit.array(folder/f'{prefix}_{suffix}.npy')
                if source.shape!=(n,72,len(order)): raise ValueError('Numeric shape '+prefix)
                idx=[order.index(x) for x in selected]
                result[:,:,pos:pos+len(idx)]=source[:,:,idx]
                pos+=len(idx)
            result.flush(); del result
        binaries=[]
        for name,names in BINARY.items():
            raw=audit.array((v134 if name=='vaso8' else v135)/(name+'_active.npy'))
            if raw.shape!=(n,72,len(names)) or np.any((raw!=0)&(raw!=1)): raise ValueError('Binary source '+name)
            binaries.append(raw)
        np.save(dest/'binary_active.npy',np.concatenate(binaries,2).astype(np.uint8))
        ctx=audit.parquet(v142/db/'BACKGROUND_CONTEXT_PROCESSED.parquet')
        audit.identity(frame,ctx,'v142_background',['row_id'])
        rawctx=audit.parquet(v133/'CONTEXT_TARGET_FREE.parquet')
        audit.identity(frame,rawctx,'v133_raw_context',['row_id'])
        names=[c for c in ctx if c!='row_id']
        if len(names)!=79 or any(not c.startswith('ctx_') for c in names): raise ValueError('Context allowlist')
        for c in names:
            expected=rawctx[c[:-10]].notna().astype(float) if c.endswith('__observed') else pd.to_numeric(rawctx[c],errors='coerce').astype(float)
            equal_values(ctx[c],expected,'v133_to_pinned_v142_background:'+c)
        audit.checks.append({'check':'all_79_context_columns_replay_to_pinned_V142','rows':n,'columns':79,'status':'PASS','historical_stale_eicu_seal_overwritten':False})
        if context_order is not None and names!=context_order: raise ValueError('Cross-database context order')
        context_order=names
        np.save(dest/'background.npy',ctx[names].to_numpy(np.float32))
        copies={'support20':(base,'support20'),'support_active':(base,'support_active'),'support_summary66':(base,'support_summary66'),'event_tokens':(base,'support_events64x24'),'event_active':(base,'support_event_active'),'action_tokens':(action,'historical_action_tokens8x35'),'action_active':(action,'historical_action_active')}
        for target,(folder,source) in copies.items():
            audit.pin(folder/(source+'.npy'))
            shutil.copyfile(folder/(source+'.npy'),dest/(target+'.npy'))
        support=np.load(dest/'support20.npy',mmap_mode='r')
        active=np.load(dest/'support_active.npy',mmap_mode='r')
        np.save(dest/'dwell.npy',observed_dwell(support,active,frame))
        br=read_json(base/'BUILD_REPORT.json')
        if not br.get('source_target_free') or br.get('outcomes_read') is not False or br.get('future_unit_end_read') is not False: raise ValueError('V120 target-free contract')
        audit.pin(base/'BUILD_REPORT.json')
        report['databases'][db]={'rows':n,'patients':int(frame.patient_key.nunique()),'episodes':int(frame.episode_key.nunique()),'units':int(frame.physical_unit_id.nunique()),'checks':audit.checks,'source_members':audit.files}
        write_json(dest/'SOURCE_IDENTITY_AUDIT.json',report['databases'][db])
        print(json.dumps({'stage':'built','database':db,'rows':n,'patients':int(frame.patient_key.nunique())}),flush=True)
    contract={'status':'V143_TARGET_FREE_INPUTS_BUILT','labels_opened':False,'numeric_order':NUMERIC_NAMES,'binary_order':BINARY_NAMES,'background_order':context_order,'numeric_groups':NUMERIC_GROUPS,'sequence_layout':SEQUENCE_LAYOUT,'sequence_dim':308,'static_dim':158,'summary_dim':132,'dwell_dim':3,'dwell_order':['log1p_observed_same_state_suffix_lower_bound_h','log1p_physical_unit_age_h','left_censored_unknown_onset'],'event_shape':[64,24],'action_shape':[8,35],'normalization':'Fit patients only; missing numeric values become model zeros only with present masks. No fit on eICU.','numeric_age_semantics':'Stored numeric_age preserves heterogeneous source ages. Model numeric_bin_recency is hours since most recent retained source-mask representative bin, not raw measurement or availability delay.','count_semantics':'Count of source fresh/observed representative bins in preceding 8 bins; not raw test count.','binary_semantics':'Source-scanned activity/evidence; zero is no recorded active evidence, not an inferred clinical negative. No invented binary observation mask.','source_boundaries':['V134 monitor5 is a direct V120 common14 subset, not a new measurement source.','V137 array row identity is linked through exact replay of all identity-bearing summary metrics, then newly content-pinned.','No full raw-data re-extraction or complete available-time replay performed by this adapter.','V133 background includes time-available context/weight but no duplicate numeric physiology summary.','V142 numerical/binary summaries are not extra model inputs; support_summary66 describes support history only.'],'augmentation':'Training-only variable/group/time-block deletion. Mask-derived recency/count recomputed. Carried descendants of removed representatives are suppressed; action physiological deltas removed during augmentation to prevent deleted-value feedback.','adapter_sha256':sha(Path(__file__)),'databases':{k:{x:v[x] for x in ('rows','patients','episodes','units')} for k,v in report['databases'].items()}}
    write_json(output/'INPUT_CONTRACT.json',contract)
    write_json(output/'SEQUENCE_LAYOUT.json',{'layout':SEQUENCE_LAYOUT,'numeric_groups':NUMERIC_GROUPS})
    files={str(p.relative_to(output)).replace('\\','/'):sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
    write_json(output/'INPUT.SEAL.json',{'status':'SEALED_TARGET_FREE_ADAPTER_INPUT','files':files,'labels_opened':False})
    print(json.dumps({'status':'COMPLETE','output':str(output),'sequence_dim':308,'static_dim':158,'dwell_dim':3}),flush=True)


def robust_stats(values):
    center=[]; scale=[]
    for j in range(values.shape[-1]):
        v=values[...,j].ravel(); v=v[np.isfinite(v)]
        center.append(float(np.median(v)) if len(v) else 0.)
        scale.append(float(max(np.quantile(v,.75)-np.quantile(v,.25),.1)) if len(v) else 1.)
    return center,scale


def recency_and_count(mask):
    mask=np.asarray(mask,bool)
    positions=np.arange(72)[None,:,None]
    last=np.maximum.accumulate(np.where(mask,positions,-72),axis=1)
    age=np.clip(positions-last,0,72).astype(np.float32)
    cumulative=np.cumsum(mask,axis=1,dtype=np.int16)
    count=cumulative.copy(); count[:,8:]-=cumulative[:,:-8]
    return age,count.astype(np.float32)


def latest_known_snapshot(raw,source_age):
    """Select retained, issue-visible values without marking carried values fresh.

    V120/V134 ages are relative to hourly endpoints; reject measurements older
    than 72h at issue. V135/V137 sparse event bins already bound event age to
    72h; V137 strict issue availability is screened by numeric() before this.
    Freshness remains the shared source-mask bin recency, not an invented exact
    timestamp or a dense hourly imputation. Call only AFTER augmentation.
    """
    visible=np.isfinite(raw)
    age_at_issue=np.asarray(source_age[:,:,:23])+np.arange(71,-1,-1)[None,:,None]
    visible[:,:,:23] &= np.isfinite(age_at_issue)&(age_at_issue>0)&(age_at_issue<=72.00002)
    last=np.max(np.where(visible,np.arange(72)[None,:,None],-1),axis=1)
    selected=np.take_along_axis(raw,np.maximum(last,0)[:,None,:],axis=1)[:,0]
    return np.where(last>=0,selected,np.nan).astype(np.float32)


class Inputs:
    sequence_dim=308
    static_dim=158
    summary_dim=132
    dwell_dim=3
    sequence_layout=SEQUENCE_LAYOUT

    def __init__(self,bundle_dir,database=None,verify=True):
        self.directory=Path(bundle_dir)
        if database is not None: self.directory/=database
        self.database=self.directory.name
        root=self.directory.parent
        self.contract=read_json(root/'INPUT_CONTRACT.json')
        if verify:
            seal=read_json(root/'INPUT.SEAL.json')
            for rel,digest in seal['files'].items():
                if rel.startswith(self.database+'/') or '/' not in rel:
                    if sha(root/rel)!=digest: raise ValueError('Portable input drift: '+rel)
        self.frame=pd.read_parquet(self.directory/'frame.parquet')
        self.arr={n:np.load(self.directory/(n+'.npy'),mmap_mode='r',allow_pickle=False) for n in RAW_ARRAYS}
        self.rng=np.random.default_rng(14307)

    def numeric(self,ix):
        raw=np.array(self.arr['numeric_values'][ix],np.float32,copy=True)
        fresh=np.array(self.arr['numeric_mask'][ix],bool,copy=True)
        # V137 age is (issue-available)/60. Its builder accepted equality;
        # V143 preserves the frozen strict-prefix convention: available < issue.
        eligible=np.asarray(self.arr['numeric_age'][ix,:,27:48])>0
        raw[:,:,27:48]=np.where(eligible,raw[:,:,27:48],np.nan)
        fresh[:,:,27:48] &= eligible
        return raw,fresh

    def fit_stats(self,fit_ix,seed):
        if self.database!='mimic': raise ValueError('Only MIMIC may fit preprocessing')
        fit_ix=np.asarray(fit_ix,dtype=np.int64)
        if len(fit_ix)==0 or len(np.unique(fit_ix))!=len(fit_ix): raise ValueError('Invalid fit indices')
        sample=np.random.default_rng(seed).choice(fit_ix,min(len(fit_ix),4096),replace=False)
        value,fresh=self.numeric(sample)
        numeric_center,numeric_scale=robust_stats(np.where(fresh,value,np.nan))
        static_center,static_scale=robust_stats(np.asarray(self.arr['background'][fit_ix],np.float32))
        action=np.asarray(self.arr['action_tokens'][fit_ix],np.float32)
        active=np.asarray(self.arr['action_active'][fit_ix],bool)
        av=np.where((action[:,:,25:35]>.5)&active[:,:,None],action[:,:,15:25],np.nan)
        action_center,action_scale=robust_stats(av)
        self.rng=np.random.default_rng(seed)
        return {'numeric_center':numeric_center,'numeric_scale':numeric_scale,'static_center':static_center,'static_scale':static_scale,'action_center':action_center,'action_scale':action_scale,'fit_rows':int(len(fit_ix)),'fit_index_sha256':hashlib.sha256(fit_ix.tobytes()).hexdigest(),'seed':int(seed),'database':'mimic'}

    def numpy_batch(self,ix,stats,arm,augment=False):
        ix=np.asarray(ix,np.int64)
        a=self.arr; mode=arm.upper()
        latest_snapshot=mode in ('V143S_LATEST','V144S_SNAPSHOT')
        snapshot=mode in ('S','SNAPSHOT','V143S_SNAPSHOT','V143S_LATEST','V144S_SNAPSHOT')
        no_course='NO_COURSE' in mode
        no_feedback='NO_FEEDBACK' in mode or snapshot
        augment=bool(augment) and 'NO_MASK_AUGMENT' not in mode
        if augment and self.database!='mimic': raise ValueError('Cannot augment external data')
        raw,fresh=self.numeric(ix)
        augmented_rows=np.zeros(len(ix),bool)
        if augment:
            drop=np.broadcast_to(self.rng.random((len(ix),1,48))<.08,raw.shape).copy()
            for row in range(len(ix)):
                if self.rng.random()<.25:
                    lo,hi=list(NUMERIC_GROUPS.values())[self.rng.integers(len(NUMERIC_GROUPS))]
                    drop[row,:,lo:hi]=True
                if self.rng.random()<.25:
                    start=int(self.rng.integers(0,64)); width=int(self.rng.integers(4,13))
                    drop[row,start:min(start+width,72),:]=True
            augmented_rows=np.any(drop & np.isfinite(raw),axis=(1,2))
            # A deleted carried representative remains deleted until an observed new representative.
            contaminated=np.zeros((len(ix),48),bool)
            for hour in range(72):
                contaminated=np.where(fresh[:,hour],drop[:,hour],contaminated|drop[:,hour])
                raw[:,hour]=np.where(contaminated|drop[:,hour],np.nan,raw[:,hour])
            fresh &= ~drop & np.isfinite(raw)
        bin_age,count=recency_and_count(fresh)
        if latest_snapshot:
            raw[:,-1]=latest_known_snapshot(raw,np.asarray(a['numeric_age'][ix]))
        present=np.isfinite(raw)
        center=np.asarray(stats['numeric_center'],np.float32)[None,None,:]
        scale=np.asarray(stats['numeric_scale'],np.float32)[None,None,:]
        value=np.clip(np.where(present,(raw-center)/scale,0.),-5,5)
        age=np.log1p(bin_age)/np.log(73.)
        binary=np.asarray(a['binary_active'][ix],np.float32)
        support=np.asarray(a['support20'][ix],np.float32); sp=np.isfinite(support)
        sv=np.sign(np.where(sp,support,0.))*np.log1p(np.abs(np.where(sp,support,0.)))
        relative=np.broadcast_to(np.linspace(-1.,0.,72,dtype=np.float32)[None,:,None],(len(ix),72,1))
        active=np.asarray(a['support_active'][ix],np.float32)[:,:,None]
        seq=np.concatenate((value,present.astype(np.float32),fresh.astype(np.float32),age,count/8,binary,np.clip(sv,-6,6),sp.astype(np.float32),relative,active),2).astype(np.float32)
        static=np.asarray(a['background'][ix],np.float32); known=np.isfinite(static)
        sc=np.asarray(stats['static_center'],np.float32); ss=np.asarray(stats['static_scale'],np.float32)
        static=np.concatenate((np.clip(np.where(known,(static-sc)/ss,0.),-5,5),known.astype(np.float32)),1).astype(np.float32)
        summary=np.asarray(a['support_summary66'][ix],np.float32); sk=np.isfinite(summary); clean=np.where(sk,summary,0.)
        summary=np.concatenate((np.clip(np.sign(clean)*np.log1p(np.abs(clean)),-6,6),sk.astype(np.float32)),1).astype(np.float32)
        dwell=np.array(a['dwell'][ix],copy=True)
        events=np.array(a['event_tokens'][ix],np.float32,copy=True); events=np.nan_to_num(events,nan=0.)
        events[:,:,16:19]=np.sign(events[:,:,16:19])*np.log1p(np.abs(events[:,:,16:19]))
        event_active=np.array(a['event_active'][ix],bool,copy=True)
        action=np.array(a['action_tokens'][ix],np.float32,copy=True)
        action_active=np.array(a['action_active'][ix],bool,copy=True)
        observed=action[:,:,25:35]>.5
        ac=np.asarray(stats['action_center'],np.float32); ass=np.asarray(stats['action_scale'],np.float32)
        action[:,:,15:25]=np.clip(np.where(observed,(action[:,:,15:25]-ac)/ass,0.),-5,5)
        if augment: action[augmented_rows,:,15:35]=0. # unaffected rows retain historical physiological feedback
        if no_course:
            seq[:,:,266:306]=0.; seq[:,:,307]=0.; summary[:]=0.; dwell[:]=0.; events[:]=0.; event_active[:]=False
        if snapshot:
            seq[:,:,192:240]=0.; summary[:]=0.; events[:]=0.; event_active[:]=False
        if no_feedback: action[:]=0.; action_active[:]=False
        for tokens,mask in ((events,event_active),(action,action_active)):
            empty=~mask.any(1); mask[empty,0]=True; tokens[empty,0]=0.
        result={'current':self.frame.current_state.iloc[ix].to_numpy(np.int64),'sequence':seq,'static':static,'dwell':dwell,'summary':summary,'event_tokens':events,'event_active':event_active,'action_tokens':action,'action_active':action_active}
        if seq.shape!=(len(ix),72,308) or any(not np.isfinite(v).all() for v in result.values()): raise ValueError('Nonfinite or malformed batch')
        return result

    def batch(self,ix,stats,arm,device,augment=False):
        import torch
        return {k:torch.as_tensor(v,device=device) for k,v in self.numpy_batch(ix,stats,arm,augment).items()}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--content-pin',type=Path,required=True)
    args=parser.parse_args()
    build(args.project,args.output,args.content_pin)
