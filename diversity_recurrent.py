"""C33: Four-member diversity-aware recurrent ensemble; temporal cross-fitting.
2020 is a retrospective assessment, never used for configuration selection.
Run with python diversity_recurrent.py --state Bihar --mode FULL.
"""
import os
os.environ.setdefault('KERAS_BACKEND','tensorflow')
import argparse, hashlib, json, itertools, time, uuid, zipfile, tempfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

MEMBERS=['RNN','GRU','GRU-LSTM','Bi-GRU']
FEATURES=['Temperature','pH','EC','BOD']
IDS=['Station_Code','Station_Name','State','Year','Extrema_Type']
COLS=['Pred_'+m for m in MEMBERS]
STATES=['Uttar Pradesh','Bihar','West Bengal']
YEARS=[2016,2017,2018,2019]
CATEGORIES=['MIN_MAX','MAX_MIN']
EXPECTED_SHA='ebbdf8d833d175452860ce2defcade1564288d2a614e71178c72e393db7f6001'
VERSION='C33_v6_1'
METRICS=['MSE','RMSE','R2','IA','PBIAS']

def check(ok,msg):
    if not ok: raise ValueError(msg)

def atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(temp,path)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()

def setup(require_gpu):
    global keras, ops, layers
    import keras
    from keras import ops,layers
    backend=keras.backend.backend(); devices=[]
    if backend=='tensorflow':
        import tensorflow as tf
        devices=tf.config.list_physical_devices('GPU')
        if require_gpu and not devices: raise RuntimeError('No GPU detected; enable GPU and restart the runtime.')
        if devices:
            try:
                tf.config.set_visible_devices(devices[0],'GPU')
                tf.config.experimental.set_memory_growth(devices[0],True)
            except RuntimeError as e:
                raise RuntimeError('Restart kernel: GPU already initialized before setup.') from e
            with tf.device('/GPU:0'):
                a=tf.ones((32,32)); z=tf.matmul(a,a)
            check('GPU:0' in z.device.upper(),'GPU computation failed')
            print('GPU COMPUTATION VERIFIED:',z.device,flush=True)
        tf.config.experimental.enable_op_determinism()
        runtime=dict(backend=backend,keras=keras.__version__,tensorflow=tf.__version__,gpu=[tf.config.experimental.get_device_details(d).get('device_name',d.name) for d in devices[:1]])
    else:
        if require_gpu: raise RuntimeError('FULL requires TensorFlow GPU; only CPU SMOKE is supported for other backends.')
        import torch
        runtime=dict(backend=backend,keras=keras.__version__,torch=torch.__version__,gpu=[])
        torch.set_num_threads(1)
    print('Runtime:',runtime,flush=True);return runtime

def load_data(path):
    check(sha(path)==EXPECTED_SHA,'Dataset differs from corrected source snapshot.')
    d=pd.read_csv(path,dtype={'Station_Code':str,'BOD':str},keep_default_na=False)
    check(len(d)==256 and not d.duplicated(['Station_Code','Year','Extrema_Type']).any(),'Bad record IDs')
    bdl=d.BOD.str.upper().eq('BDL');check(bdl.sum()==1,'Unexpected BDL')
    d['BDL']=bdl;d.loc[bdl,'BOD']='0'
    for col in FEATURES+['DO']: d[col]=pd.to_numeric(d[col],errors='raise')
    check(np.isfinite(d[FEATURES+['DO']]).all().all(),'Nonfinite data')
    return d

def prepare(raw,state,train_end,eval_year):
    # Fit rules on predictor rows 2013..train_end and target scaler on 2014..train_end only.
    # For 2020 use 2019 predictors as input context, never its DO in the base fit.
    d=raw[(raw.State==state)&(raw.Year<=eval_year)].copy().reset_index(drop=True)
    train=d.Year<=train_end; target=train&(d.Year>=2014)
    x=d[FEATURES].copy(); ref=x.loc[train].copy(); rules=[]
    for c in FEATURES:
        q1,q3=ref[c].quantile([.25,.75]);lo=q1-1.5*(q3-q1);hi=q3+1.5*(q3-q1)
        rep=float(ref.loc[ref[c].between(lo,hi),c].mean());flag=~x[c].between(lo,hi)
        if c=='BOD': flag &= ~d.BDL
        x.loc[flag,c]=rep; rules.append(dict(feature=c,lower=float(lo),upper=float(hi),replacement=rep))
    xs=MinMaxScaler().fit(x.loc[train]); x=xs.transform(x)
    ys=MinMaxScaler().fit(d.loc[target,['DO']].to_numpy())
    key={tuple(k):i for i,k in enumerate(d[['Station_Code','Year','Extrema_Type']].itertuples(index=False,name=None))}
    def split(mask):
        ix=np.flatnonzero(mask.to_numpy()); arr=[]
        for i in ix:
            s,y,c=d.loc[i,['Station_Code','Year','Extrema_Type']]; arr.append(x[[key[(s,y-1,c)],key[(s,y,c)]]])
        ids=d.iloc[ix][IDS].reset_index(drop=True); y=d.iloc[ix].DO.to_numpy(float)
        return np.asarray(arr,np.float32),ys.transform(y[:,None]).astype('float32'),y,ids
    return split(target),split(d.Year==eval_year),ys,rules

def objective(beta):
    # Equivalent to (1-beta)*mean individual squared error + beta*ensemble squared error.
    # beta in [0,1) keeps an individual accuracy term; no unbounded negative penalty.
    def loss(y,p):
        y=ops.reshape(y,(-1,1)); mean=ops.mean(p,axis=-1,keepdims=True)
        return (1-beta)*ops.mean(ops.square(p-y),axis=-1)+beta*ops.mean(ops.square(mean-y),axis=-1)
    return loss

def build(h,beta,seed,smoke):
    keras.backend.clear_session();keras.utils.set_random_seed(seed)
    x=keras.Input((2,4),name='water_quality');outputs=[]
    for m in MEMBERS:
        if m=='RNN': z=layers.SimpleRNN(h)(x)
        elif m=='GRU': z=layers.GRU(h,reset_after=True)(x)
        elif m=='GRU-LSTM': z=layers.GRU(h,return_sequences=True,reset_after=True)(x);z=layers.LSTM(4 if smoke else 100)(z)
        else: z=layers.Bidirectional(layers.GRU(h,reset_after=True),merge_mode='concat')(x)
        z=layers.Dropout(.1)(z);outputs.append(layers.Dense(1)(z))
    model=keras.Model(x,layers.Concatenate()(outputs));model.compile(optimizer=keras.optimizers.Adam(.01),loss=objective(beta))
    return model


# Completed-fit snapshots. No credentials are stored in the checkpoint or report.
_snapshot_clock={}
def snapshot(out,force=False):
    out=Path(out); now=time.monotonic()
    if not force and out in _snapshot_clock and now-_snapshot_clock[out]<1800:return
    files=[out/'protocol.json']+sorted((out/'checkpoints').glob('*.json'))
    if (out/'frozen_selection.json').exists():files.append(out/'frozen_selection.json')
    dest=out.with_name(out.name+'_checkpoint_snapshot.zip');tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(f,f.relative_to(out))
    with zipfile.ZipFile(tmp) as z:check(z.testzip() is None,'Corrupt checkpoint snapshot')
    os.replace(tmp,dest);_snapshot_clock[out]=now
    print('SNAPSHOT',len(files),'files',dest,flush=True)
    handle=os.environ.get('GANGA_V6_PRIVATE_BACKUP','')
    if handle:
        check(os.environ.get('GANGA_V6_PRIVATE_CONFIRMED')=='1','Confirm dedicated private dataset before upload')
        import kagglehub
        with tempfile.TemporaryDirectory() as td:
            shutil.copy2(dest,Path(td)/dest.name)
            kagglehub.dataset_upload(handle,td,version_notes=out.name)
        print('Backup upload returned; verify dataset version in Kaggle.',flush=True)

def restore(archive,out):
    # Restore only to an empty directory; protocol identity verified by run_state next.
    out=Path(out);check(not out.exists() or not any(out.iterdir()),'Restore requires empty project')
    with zipfile.ZipFile(archive) as z:
        check(z.testzip() is None,'Corrupt snapshot');names=z.namelist()
        check(len(names)==len(set(names)) and 'protocol.json' in names,'Invalid snapshot contents')
        for name in names:
            pp=Path(name);check(name in ['protocol.json','frozen_selection.json'] or (len(pp.parts)==2 and pp.parts[0]=='checkpoints' and pp.suffix=='.json' and pp.name not in ['..','.']),'Unexpected snapshot member')
        for name in names:
            target=out/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))

def run_fit(raw,state,train_end,eval_year,cfg,seed,run,smoke,path,protocol_id):
    meta=dict(protocol_id=protocol_id,state=state,train_end=train_end,eval_year=eval_year,config=cfg,seed=seed,run=run)
    tr,ev,ys,rules=prepare(raw,state,train_end,eval_year)
    x,y,_,_=tr; xe,_,actual,ids=ev
    if path.exists():
        c=json.loads(path.read_text());check(c['meta']==meta,'Checkpoint identity mismatch: '+str(path))
        pred=np.asarray(c['predictions'],float);check(pred.shape==(len(ids),4) and np.isfinite(pred).all(),'Invalid checkpoint predictions')
        check(c['ids']==ids.to_dict('records'),'Checkpoint record mismatch')
        print('REUSE',state,eval_year,cfg,run,flush=True)
    else:
        print('START',state,eval_year,cfg,'run',run,flush=True);start=time.monotonic()
        model=build(cfg['h'],cfg['beta'],seed,smoke)
        hist=model.fit(x,y,epochs=cfg['epochs'],batch_size=cfg['batch'],shuffle=True,verbose=0)
        check(np.isfinite(hist.history['loss']).all(),'Nonfinite training loss')
        pred=model.predict(xe,verbose=0);pred=ys.inverse_transform(pred.reshape(-1,1)).reshape(-1,4).astype(float)
        check(pred.shape==(len(ids),4) and np.isfinite(pred).all(),'Nonfinite predictions')
        atomic(path,dict(meta=meta,ids=ids.to_dict('records'),predictions=pred.tolist(),rules=rules,training_loss=[float(v) for v in hist.history['loss']],seconds=time.monotonic()-start))
        print('SAVED',path.name,flush=True)
        snapshot(path.parent.parent)
    result=ids.assign(Run=run,Seed=seed,Observed_DO=actual)
    for i,col in enumerate(COLS): result[col]=pred[:,i]
    return result

def calibrate(frame,kind):
    # Average repetitions at the observation level for estimating two category corrections.
    # Repetitions are not independent environmental samples. Apply same correction per run.
    a=frame.groupby(IDS,as_index=False)[COLS+['Observed_DO']].mean(); p=a[COLS].mean(axis=1)
    pars={}
    for c in CATEGORIES:
        mask=a.Extrema_Type==c; x=p[mask].to_numpy(); y=a.loc[mask,'Observed_DO'].to_numpy();mu=float(x.mean());res=y-x
        b=0.;s=1.
        if kind!='none': b=float(res.mean()/2) # fixed 50% bias shrinkage
        if kind=='affine':
            xc=x-mu; s=1+float(np.mean(xc*(res-res.mean()))/(np.mean(xc**2)+1.0)) # 1 (mg/L)^2 penalty
        pars[c]=dict(center=mu,bias=b,slope=s)
    return pars

def apply(frame,pars):
    p=frame[COLS].mean(axis=1).to_numpy(); out=p.copy()
    for c,v in pars.items():
        m=(frame.Extrema_Type==c).to_numpy();out[m]=p[m]+v['bias']+(v['slope']-1)*(p[m]-v['center'])
    return out

def metrics(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float);e=y-p;mse=np.mean(e**2)
    return dict(MSE=mse,RMSE=np.sqrt(mse),R2=1-np.sum(e**2)/np.sum((y-y.mean())**2),IA=1-np.sum(e**2)/np.sum((abs(p-y.mean())+abs(y-y.mean()))**2),PBIAS=100*e.sum()/y.sum())

def diversity(frame):
    a=frame.groupby(IDS,as_index=False)[COLS+['Observed_DO']].mean(); p=a[COLS].to_numpy();e=p-a.Observed_DO.to_numpy()[:,None];corr=pd.DataFrame(e,columns=MEMBERS).corr();return corr,float(np.mean(np.var(p,axis=1)))

def run_state(raw,state,out,mode,runtime,refpath):
    smoke=mode=='SMOKE'; repeats=1 if smoke else 10
    cfgs=[dict(h=4 if smoke else 50,batch=8,beta=b,epochs=e) for b,e in itertools.product([0.,.5] if smoke else [0.,.25,.5],[2] if smoke else [50,150])]
    kinds=['none','bias','affine'];out=Path(out)/f'{VERSION}_{state.lower().replace(" ","_")}_{mode.lower()}';out.mkdir(parents=True,exist_ok=True)
    protocol=dict(version=VERSION,source_code=sha(__file__),dataset_sha=EXPECTED_SHA,state=state,mode=mode,runtime=runtime,configs=cfgs,repeats=repeats,fold_years=YEARS,calibration=kinds,selection='mean prequential 2017-2019 MSE; ties by config index then calibration order',test_year=2020)
    pid=digest(protocol); pf=out/'protocol.json'
    if pf.exists(): check(json.loads(pf.read_text())==protocol,'Protocol changed; use new output directory.')
    else: atomic(pf,protocol)
    # Development frame excludes all 2020 rows. Fit each fold on data strictly earlier than that fold.
    dev=raw[raw.Year<=2019].copy(); oof={};rank=[];foldrows=[]
    for i,cfg in enumerate(cfgs):
        records=[]
        for year in YEARS:
            for run in range(1,repeats+1):
                records.append(run_fit(dev,state,year-1,year,cfg,42+run-1,run,smoke,out/'checkpoints'/f'dev_{i}_{year}_{run}.json',pid))
        d=pd.concat(records,ignore_index=True);oof[i]=d;d.to_csv(out/f'oof_config_{i}.csv',index=False)
        for kind in kinds:
            scores=[]
            for year in YEARS[1:]:
                pars=calibrate(d[d.Year<year],kind);v=d[d.Year==year]; mse=float(np.mean((v.Observed_DO-apply(v,pars))**2));scores.append(mse);foldrows.append(dict(Config=i,Calibration=kind,Year=year,MSE=mse))
            rank.append(dict(Config=i,Calibration=kind,CalibrationOrder=kinds.index(kind),CV_MSE=float(np.mean(scores)),**cfg))
    r=pd.DataFrame(rank).sort_values(['CV_MSE','Config','CalibrationOrder']);r.to_csv(out/'validation_ranking.csv',index=False);pd.DataFrame(foldrows).to_csv(out/'validation_year_metrics.csv',index=False)
    best=r.iloc[0];i=int(best.Config);kind=str(best.Calibration);cfg=cfgs[i];pars=calibrate(oof[i],kind)
    # Freeze before any 2020 inference. Ablation uses beta=0 at the selected epoch budget, same calibration rule.
    ai=next(j for j,c in enumerate(cfgs) if c['epochs']==cfg['epochs'] and c['beta']==0.)
    abpars=calibrate(oof[ai],kind)
    frozen=dict(protocol_id=pid,config_index=i,config=cfg,calibration=kind,parameters=pars,ablation_index=ai,ablation_parameters=abpars,retrospective_2020=True)
    fp=out/'frozen_selection.json'
    if fp.exists(): check(json.loads(fp.read_text())==frozen,'Frozen selection mismatch')
    else:atomic(fp,frozen)
    print('FROZEN',state,frozen,flush=True)
    snapshot(out,force=True)
    results=[];runs=[]
    for j in sorted({i,ai}):
        final=pd.concat([run_fit(raw,state,2018,2020,cfgs[j],1042+run-1,run,smoke,out/'checkpoints'/f'final_{j}_{run}.json',pid) for run in range(1,repeats+1)],ignore_index=True)
        final.to_csv(out/f'final_members_config_{j}.csv',index=False)
        variants={}
        if j==i:
            variants['V6-Proposed']=apply(final,pars);variants['V6-Uncalibrated']=final[COLS].mean(axis=1).to_numpy()
            for m,c in zip(MEMBERS,COLS): variants['V6-Joint-'+m]=final[c].to_numpy()
        if j==ai: variants['V6-Beta0-Ablation']=apply(final,abpars)
        for m,p in variants.items():
            z=final[IDS+['Run','Seed','Observed_DO']].assign(Model=m,Predicted_DO=p);results.append(z)
        corr,dis=diversity(oof[j]);corr.to_csv(out/f'oof_error_correlation_{j}.csv');atomic(out/f'oof_diversity_{j}.json',dict(mean_disagreement=dis))
    pred=pd.concat(results,ignore_index=True);pred.to_csv(out/'test_predictions.csv',index=False)
    for (m,run),g in pred.groupby(['Model','Run']):runs.append(dict(State=state,Model=m,Run=run,**metrics(g.Observed_DO,g.Predicted_DO)))
    t=raw[(raw.State==state)&(raw.Year==2020)];hist=raw[(raw.State==state)&raw.Year.between(2014,2018)].groupby('Extrema_Type').DO.mean();runs.append(dict(State=state,Model='Historical extrema mean',Run=1,**metrics(t.DO,t.Extrema_Type.map(hist))))
    rr=pd.DataFrame(runs)
    if not smoke and refpath and Path(refpath).is_file():
        ref=pd.read_csv(refpath);check(ref.Dataset_SHA256.eq(EXPECTED_SHA).all(),'Reference dataset mismatch');ref=ref[ref.State==state].copy();ref.Model='V3-'+ref.Model;rr=pd.concat([rr,ref[rr.columns]],ignore_index=True)
    rr.to_csv(out/'test_run_metrics.csv',index=False);summary=rr.groupby(['State','Model'])[METRICS].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary=summary.reset_index().sort_values('MSE_mean');summary.to_csv(out/'test_comparison.csv',index=False)
    snapshot(out,force=True)
    shutil.make_archive(str(out)+'_report_bundle','zip',root_dir=out)
    print(('SMOKE ONLY\n' if smoke else 'RETROSPECTIVE 2020\n')+summary.to_string(index=False),flush=True);return out

def main(argv=None):
    base=Path(__file__).resolve().parent;p=argparse.ArgumentParser();p.add_argument('--state',choices=STATES,required=True);p.add_argument('--mode',choices=['SMOKE','FULL'],required=True);p.add_argument('--data',default=str(base/'Ganga_River_CPCB_2013_2020.csv'));p.add_argument('--reference',default=str(base/'v3_reference_run_metrics.csv'));p.add_argument('--output',default=str(Path.cwd()/'Ganga_DO_experiments'));p.add_argument('--allow-cpu-smoke',action='store_true');p.add_argument('--restore-zip',default='');a=p.parse_args(argv)
    if a.restore_zip or os.environ.get('GANGA_V6_PRIVATE_BACKUP'):check(a.state!='All three states','Use one state per backup/restore handle')
    if os.environ.get('GANGA_V6_PRIVATE_BACKUP'):check(os.environ.get('GANGA_V6_PRIVATE_CONFIRMED')=='1','Confirm dedicated private dataset')
    if a.restore_zip:restore(a.restore_zip,Path(a.output)/f'{VERSION}_{a.state.lower().replace(chr(32),chr(95))}_{a.mode.lower()}')
    runtime=setup(require_gpu=not(a.mode=='SMOKE' and a.allow_cpu_smoke));raw=load_data(a.data)
    for s in STATES if a.state=='All three states' else [a.state]:run_state(raw,s,a.output,a.mode,runtime,a.reference)
if __name__=='__main__': main()
