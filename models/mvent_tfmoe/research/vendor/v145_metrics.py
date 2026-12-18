"""Natural-distribution known-subset scores with patient-cluster uncertainty.

Intervals do not correct informative outcome missingness. No threshold is fit
here. Empty denominators/one-class AUC are null, never fabricated successes.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score

def ratio(a,b):return float(a/b) if b else None

class PreparedBinary:
    """Sort score ties once; exact weighted ROC/AP for cluster bootstraps."""
    def __init__(self,y,p):
        self.y=np.asarray(y,int);self.p=np.asarray(p,float)
        self.order=np.argsort(-self.p,kind='stable')
        self.starts=np.r_[0,np.flatnonzero(np.diff(self.p[self.order]))+1] if len(self.y) else np.array([],int)
        q=np.clip(self.p,1e-15,1-1e-15)
        self.errors=(self.p-self.y)**2;self.nll=-(self.y*np.log(q)+(1-self.y)*np.log1p(-q))
        self.bins=np.minimum((self.p*10).astype(int),9)
    def __call__(self,w=None):
        w=np.ones(len(self.y)) if w is None else np.asarray(w,float)
        n=w.sum();pos=np.dot(w,self.y);neg=n-pos
        if n<=0:return {k:None for k in ('AUROC','AP','Brier','NLL','ECE')}
        pg=np.add.reduceat((w*self.y)[self.order],self.starts)
        ng=np.add.reduceat((w*(1-self.y))[self.order],self.starts)
        tp=np.cumsum(pg);fp=np.cumsum(ng)
        precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0)
        ece=np.abs(np.bincount(self.bins,weights=w*(self.p-self.y),minlength=10)).sum()/n
        return {'AUROC':float(np.dot(pg,neg-fp+.5*ng)/(pos*neg)) if pos>0 and neg>0 else None,
            'AP':float(np.dot(pg,precision)/pos) if pos>0 else None,
            'Brier':float(np.dot(w,self.errors)/n),'NLL':float(np.dot(w,self.nll)/n),'ECE':float(ece)}

def binary_values(y,p,w=None):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.ones(len(y)) if w is None else np.asarray(w,float)
    n=w.sum();pos=np.dot(w,y);neg=n-pos
    if n<=0:return {k:None for k in ('AUROC','AP','Brier','NLL','ECE')}
    q=np.clip(p,1e-15,1-1e-15)
    brier=np.dot(w,(p-y)**2)/n;nll=-np.dot(w,y*np.log(q)+(1-y)*np.log1p(-q))/n
    ece=0.
    bins=np.minimum((p*10).astype(int),9)
    for b in range(10):
        take=bins==b;count=w[take].sum()
        if count:ece+=abs(np.dot(w[take],p[take]-y[take]))/n
    return {'AUROC':float(roc_auc_score(y,p,sample_weight=w)) if pos>0 and neg>0 else None,
            'AP':float(average_precision_score(y,p,sample_weight=w)) if pos>0 else None,
            'Brier':float(brier),'NLL':float(nll),'ECE':float(ece)}

def cluster_ci(patient,metric,repeats=2000,seed=14508):
    codes,people=pd.factorize(np.asarray(patient),sort=True)
    if len(people)<2:return {'repeats':repeats,'patients':len(people),'CI95':{},'reason':'fewer than two patients'}
    rng=np.random.default_rng(seed);values={}
    for _ in range(repeats):
        w=np.bincount(rng.integers(0,len(people),len(people)),minlength=len(people))[codes]
        result=metric(w)
        for k,v in result.items():
            if v is not None and np.isfinite(v):values.setdefault(k,[]).append(v)
    return {'repeats':repeats,'patients':len(people),'resampling_unit':'patient',
            'CI95':{k:np.quantile(v,[.025,.975]).tolist() for k,v in values.items() if len(v)>1},
            'valid_replicates':{k:len(v) for k,v in values.items()}}

def binary_report(y,p,known,patient,repeats=2000):
    known=np.asarray(known,bool);y=np.asarray(y);p=np.asarray(p,float)
    if not np.isfinite(p).all() or np.any((p< -1e-8)|(p>1+1e-8)):raise ValueError('Invalid binary risk')
    p=np.clip(p,0,1)
    if np.any(~np.isin(y[known],[0,1])):raise ValueError('Unknown used as negative')
    yy,pp=y[known],p[known]
    report={'all_windows':len(y),'known_windows':int(known.sum()),'unknown_windows':int((~known).sum()),
        'positive_windows':int(yy.sum()),'known_patients':int(pd.Series(np.asarray(patient)[known]).nunique()),
        'estimand':'ordinary binary score conditional on known outcome; not IPCW-adjusted',
        'NLL_probability_clip':1e-15,'calibration_bins':[],**binary_values(yy,pp)}
    for b in range(10):
        ix=(np.minimum((pp*10).astype(int),9)==b)
        report['calibration_bins'].append({'bin':[b/10,(b+1)/10],'n':int(ix.sum()),
            'mean_prediction':float(pp[ix].mean()) if ix.any() else None,
            'event_fraction':float(yy[ix].mean()) if ix.any() else None})
    report['patient_CI']=cluster_ci(np.asarray(patient)[known],PreparedBinary(yy,pp),repeats)
    return report

def four_values(y,p,origin,w=None,prepared=None):
    y=np.asarray(y,int);p=np.asarray(p);origin=np.asarray(origin,int)
    w=np.ones(len(y)) if w is None else w;n=w.sum();guess=p.argmax(1)
    if n<=0:return {'accuracy':None,'macro_F1':None}
    result={'accuracy':float(np.dot(w,guess==y)/n),'P0_accuracy':float(np.dot(w,origin==y)/n),
            'delta_accuracy_P0':float(np.dot(w,(guess==y).astype(int)-(origin==y).astype(int))/n),
            'Brier':float(np.dot(w,((p-np.eye(4)[y])**2).sum(1))/n),
            'NLL':float(-np.dot(w,np.log(np.clip(p[np.arange(len(y)),y],1e-15,1)))/n)}
    f1=[];p0f1=[]
    for k in range(4):
        yy=y==k;pp=guess==k
        tp=np.dot(w,yy&pp);fp=np.dot(w,~yy&pp);fn=np.dot(w,yy&~pp);tn=np.dot(w,~yy&~pp)
        v=prepared[k](w) if prepared is not None else binary_values(yy,p[:,k],w)
        f=ratio(2*tp,2*tp+fp+fn)
        result.update({f'state{k}_{key}':val for key,val in v.items()})
        result.update({f'state{k}_{key}':val for key,val in {
            'sensitivity':ratio(tp,tp+fn),'specificity':ratio(tn,tn+fp),'PPV':ratio(tp,tp+fp),
            'NPV':ratio(tn,tn+fn),'F1':f}.items()})
        f1.append(f)
        cp=origin==k;ctp=np.dot(w,yy&cp);cfp=np.dot(w,~yy&cp);cfn=np.dot(w,yy&~cp)
        p0f1.append(ratio(2*ctp,2*ctp+cfp+cfn))
    result['macro_F1']=float(np.mean([v or 0. for v in f1]))
    result['delta_macro_F1_P0']=result['macro_F1']-float(np.mean([v or 0. for v in p0f1]))
    c=(y!=origin)&(guess==y);f=(y==origin)&(guess!=origin);wrong=(y!=origin)&(guess!=origin)&(guess!=y)
    result.update(C=float(np.dot(w,c)),F=float(np.dot(w,f)),W=float(np.dot(w,wrong)),
                  C_minus_F=float(np.dot(w,c.astype(int)-f.astype(int))),
                  correct_destination_sensitivity=ratio(np.dot(w,c),np.dot(w,y!=origin)))
    return result

def four_report(y,p,origin,known,patient,repeats=2000):
    known=np.asarray(known,bool);y=np.asarray(y)[known];p=np.asarray(p)[known];origin=np.asarray(origin)[known]
    report={'known_windows':int(known.sum()),'unknown_windows':int((~known).sum()),
            **four_values(y,p,origin)}
    prepared=[PreparedBinary(y==k,p[:,k]) for k in range(4)]
    report['patient_CI']=cluster_ci(np.asarray(patient)[known],lambda w:four_values(y,p,origin,w,prepared),repeats)
    return report

def process_reports(pred,targets,ix,legacy,repeats=2000):
    patients=pred.patient_key.to_numpy();org=pred.current_state.to_numpy(int);result={}
    for h in (8,16,24):
        labels={
          'firstdeparture':(targets[f'first{h}_y'][ix],targets[f'first{h}_eval_mask'][ix]),
          'return_completed':(targets['return_completed_path_y'][ix,h-1],targets['return_completed_path_mask'][ix,h-1]),
          'sustained4_completed':(targets['sustained4_completed_path_y'][ix,h-1],targets['sustained4_completed_path_mask'][ix,h-1])}
        for name,(y,m) in labels.items():
            col=f'risk_{name}{h}';p=pred[col].to_numpy(float)
            record=binary_report(y,p,m,patients,repeats)
            record['P0']=binary_report(y,np.zeros(len(y)),m,patients,0)
            if 'raw_'+col in pred:record['before_calibration']=binary_report(y,pred['raw_'+col],m,patients,0)
            record['origins']={str(k):binary_report(y,p,m&(org==k),patients,repeats) for k in range(4)}
            result[f'{name}{h}']=record
        firsty,firstm=labels['firstdeparture'];dest=legacy.first_event_destination.to_numpy(int)
        for a in range(4):
            for b in range(4):
                if a==b:continue
                y=((firsty==1)&(dest==b)).astype(int)
                result[f'first_edge{a}_to_{b}_h{h}']=binary_report(y,
                    pred[f'risk_firstdestination_state{b}_{h}'].to_numpy(float),firstm&(org==a),patients,repeats)
    return result
