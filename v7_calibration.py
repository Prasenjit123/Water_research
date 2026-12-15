"""C34: bounded temporal calibration refinement of a completed V6 FULL report.
No base-model retraining. Select only from 2016–2019 OOF predictions.
2020 assessment is retrospective; do not use it to choose another configuration.
Usage: python v7_calibration.py ARCHIVE.zip --output NEW_DIRECTORY
"""
import argparse, io, itertools, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

IDS=['Station_Code','Station_Name','State','Year','Extrema_Type']
COLS=['Pred_RNN','Pred_GRU','Pred_GRU-LSTM','Pred_Bi-GRU']
CATS=['MIN_MAX','MAX_MIN']
YEARS=[2016,2017,2018,2019]
# Fixed bounded candidate set; includes the original V6 calibration as reference.
GRID=[dict(bias_shrinkage=b,slope_penalty=l,slope_mode='separate')
      for b,l in itertools.product([.5,.75,1.],[.25,1.,4.])]
GRID += [dict(bias_shrinkage=b,slope_penalty=1.,slope_mode='shared') for b in [.5,.75,1.]]

def calibrate(d,cfg):
    a=d.groupby(IDS,as_index=False)[COLS+['Observed_DO']].mean()
    a['p']=a[COLS].mean(axis=1)
    pars={}; numer=[]; denom=[]
    for c in CATS:
        v=a[a.Extrema_Type==c]; x=v.p.to_numpy(); y=v.Observed_DO.to_numpy()
        if not len(v): raise ValueError('Missing extrema group')
        mu=x.mean(); xc=x-mu; r=y-x
        n=np.mean(xc*(r-r.mean())); q=np.mean(xc**2)
        numer.append(n); denom.append(q)
        pars[c]=dict(center=float(mu),bias=float(cfg['bias_shrinkage']*r.mean()),slope=float(1+n/(q+cfg['slope_penalty'])))
    if cfg['slope_mode']=='shared':
        slope=float(1+np.mean(numer)/(np.mean(denom)+cfg['slope_penalty']))
        for c in CATS: pars[c]['slope']=slope
    return pars

def apply(d,pars):
    p=d[COLS].mean(axis=1).to_numpy(); z=p.copy()
    for c,v in pars.items():
        m=d.Extrema_Type.eq(c).to_numpy(); z[m]=p[m]+v['bias']+(v['slope']-1)*(p[m]-v['center'])
    return z

def metric(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float);e=y-p;mse=np.mean(e**2)
    return dict(MSE=mse,RMSE=np.sqrt(mse),R2=1-np.sum(e**2)/np.sum((y-y.mean())**2),IA=1-np.sum(e**2)/np.sum((abs(p-y.mean())+abs(y-y.mean()))**2),PBIAS=100*e.sum()/y.sum())

def validate(d,years,state,repeats=10):
    assert set(d.Year)==set(years) and set(d.State)=={state}
    assert set(d.Extrema_Type)==set(CATS) and set(d.Run)==set(range(1,repeats+1))
    assert not d.duplicated(IDS+['Run']).any()
    assert np.isfinite(d[COLS+['Observed_DO']].to_numpy(float)).all()
    assert d.groupby(IDS).size().eq(repeats).all()
    assert d.groupby(IDS).Observed_DO.nunique().eq(1).all()
    n=12 if state=='West Bengal' else 10
    assert d.groupby(['Year','Run']).size().eq(n).all()

def read_report(path,out,expected_mode="FULL"):
    # C35: SMOKE support only; FULL mathematics and search are unchanged.
    if expected_mode not in ("FULL","SMOKE"): raise ValueError("Invalid mode")
    repeats=10 if expected_mode=="FULL" else 1
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(path) as outer:
        if outer.testzip() is not None: raise ValueError('Corrupt input archive')
        nested=[n for n in outer.namelist() if n.endswith('_'+expected_mode.lower()+'_report_bundle.zip')]
        if len(nested)>1: raise ValueError('Provide one state report at a time')
        z=zipfile.ZipFile(io.BytesIO(outer.read(nested[0]))) if nested else outer
        if z.testzip() is not None: raise ValueError('Corrupt report')
        protocol=json.loads(z.read('protocol.json'));frozen=json.loads(z.read('frozen_selection.json'))
        assert protocol['mode']==expected_mode and protocol['repeats']==repeats and protocol['version']=='C33_v6_1'
        assert protocol['dataset_sha']=='ebbdf8d833d175452860ce2defcade1564288d2a614e71178c72e393db7f6001'
        i=frozen['config_index'];state=protocol['state']
        dev=pd.read_csv(z.open(f'oof_config_{i}.csv'),dtype={'Station_Code':str})
        validate(dev,YEARS,state,repeats)
        # Check alignment with raw per-fit prediction checkpoints.
        def verify(d,prefix):
            for (year,run),g in d.groupby(['Year','Run']):
                name=f'checkpoints/{prefix}_{year}_{run}.json' if prefix.startswith('dev') else f'checkpoints/{prefix}_{run}.json'
                c=json.loads(z.read(name)); ids=pd.DataFrame(c['ids']);ids.Station_Code=ids.Station_Code.astype(str)
                h=ids.assign(**{k:np.asarray(c['predictions'])[:,j] for j,k in enumerate(COLS)})
                h=g.merge(h,on=IDS,suffixes=('','_ck'),validate='one_to_one');assert len(h)==len(g)==len(ids)
                for k in COLS: np.testing.assert_allclose(h[k],h[k+'_ck'],rtol=0,atol=1e-12)
        verify(dev,f'dev_{i}')
        rankings=[]; folds=[]
        for j,cfg in enumerate(GRID):
            scores=[]
            for year in YEARS[1:]:
                pars=calibrate(dev[dev.Year<year],cfg);v=dev[dev.Year==year]
                mse=float(np.mean((v.Observed_DO-apply(v,pars))**2));scores.append(mse)
                folds.append(dict(Config=j,Year=year,MSE=mse))
            rankings.append(dict(Config=j,CV_MSE=float(np.mean(scores)),**cfg))
        rank=pd.DataFrame(rankings).sort_values(['CV_MSE','Config']);rank.to_csv(out/'validation_ranking.csv',index=False)
        pd.DataFrame(folds).to_csv(out/'validation_year_metrics.csv',index=False)
        j=int(rank.iloc[0].Config);cfg=GRID[j];pars=calibrate(dev,cfg)
        decision=dict(state=state,base_config=frozen['config'],base_config_index=i,calibration=cfg,parameters=pars,development_CV_MSE=float(rank.iloc[0].CV_MSE),retrospective_2020=True)
        (out/'frozen_selection.json').write_text(json.dumps(decision,indent=2))
        if expected_mode=='SMOKE': (out/'SMOKE_NOT_FOR_PUBLICATION.txt').write_text('Execution check only. Not manuscript results.')
        # Only now access test predictions. Evaluate just the selected configuration.
        test=pd.read_csv(z.open(f'final_members_config_{i}.csv'),dtype={'Station_Code':str});validate(test,[2020],state,repeats);verify(test,f'final_{i}')
        test['Predicted_DO']=apply(test,pars);test.to_csv(out/'test_predictions.csv',index=False)
        rows=[dict(State=state,Model='V7-Calibration',Run=int(r),**metric(g.Observed_DO,g.Predicted_DO)) for r,g in test.groupby('Run')]
        run=pd.DataFrame(rows);run.to_csv(out/'test_run_metrics.csv',index=False)
        summary=run.groupby(['State','Model'])[['MSE','RMSE','R2','IA','PBIAS']].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary=summary.reset_index()
        # Additional diagnostic, not a candidate and never used for calibration selection.
        # Compare with category means using exactly the same development targets.
        dev_unique=dev.groupby(IDS,as_index=False).Observed_DO.mean()
        target_mean=dev_unique.groupby('Extrema_Type').Observed_DO.mean()
        distinct=test.drop_duplicates(IDS).copy()
        distinct['Predicted_DO']=distinct.Extrema_Type.map(target_mean)
        diagnostic=dict(State=state,Model='2016-2019 extrema mean diagnostic',**{k+'_mean':v for k,v in metric(distinct.Observed_DO,distinct.Predicted_DO).items()})
        diagnostic['development_years']='2016-2019';diagnostic['calibration_selection_used']=False
        pd.DataFrame([diagnostic]).to_csv(out/'matched_history_diagnostic.csv',index=False)
        dcv=[]
        for year in YEARS[1:]:
            h=dev_unique[dev_unique.Year<year].groupby('Extrema_Type').Observed_DO.mean();g=dev_unique[dev_unique.Year==year]
            dcv.append(dict(Year=year,**metric(g.Observed_DO,g.Extrema_Type.map(h))))
        pd.DataFrame(dcv).to_csv(out/'matched_history_development.csv',index=False)
        comp=pd.concat([pd.read_csv(z.open('test_comparison.csv')),summary,pd.DataFrame([{k:v for k,v in diagnostic.items() if k not in ['development_years','calibration_selection_used']}])],ignore_index=True).sort_values('MSE_mean');comp.to_csv(out/'test_comparison.csv',index=False)
        print(rank.to_string(index=False));print(json.dumps(decision,indent=2));print(comp.head(8).to_string(index=False))
        if z is not outer:z.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--output',default='V7_calibration_results');p.add_argument('--mode',choices=['FULL','SMOKE'],default='FULL');a=p.parse_args();read_report(a.archive,a.output,a.mode)
