"""C38: SA-CRE, frozen 36-candidate rolling calibration; retrospective 2020."""
from pathlib import Path
import itertools, json, zipfile
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from v7_calibration import validate

IDS=['Station_Code','Station_Name','State','Year','Extrema_Type']
COLS=['Pred_RNN','Pred_GRU','Pred_GRU-LSTM','Pred_Bi-GRU']
CATS=['MIN_MAX','MAX_MIN']
YEARS=[2016,2017,2018,2019]
# Frozen finite candidate grid. k=None means no station adjustment.
# k=2,4 implies shrinkage towards category mean with 2 or 4 pseudo-years.
GRID=[dict(eta=e,penalty=l,mode=m,k=k) for e,l,m in [(e,l,'separate') for e,l in itertools.product([.5,.75,1.],[.25,1.,4.])]+[(e,1.,'shared') for e in [.5,.75,1.]] for k in [None,2,4]]
def check(b,msg):
    if not b: raise ValueError(msg)
def metrics(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float);e=y-p
    return dict(MSE=np.mean(e**2),RMSE=np.sqrt(np.mean(e**2)),R2=1-np.sum(e**2)/np.sum((y-y.mean())**2),IA=1-np.sum(e**2)/np.sum((abs(p-y.mean())+abs(y-y.mean()))**2),PBIAS=100*e.sum()/y.sum())
def base(d,pars):
    p=d[COLS].mean(axis=1).to_numpy();z=p.copy()
    for c,v in pars.items():
        ix=d.Extrema_Type.eq(c).to_numpy();z[ix]=p[ix]+v['bias']+(v['slope']-1)*(p[ix]-v['center'])
    return z
def fit(d,cfg):
    a=d.groupby(IDS,as_index=False)[COLS+['Observed_DO']].mean();a['p']=a[COLS].mean(axis=1)
    pars={};num=[];den=[]
    for c in CATS:
        g=a[a.Extrema_Type==c];x=g.p.to_numpy();y=g.Observed_DO.to_numpy();r=y-x;mu=x.mean();xc=x-mu
        n=np.mean(xc*(r-r.mean()));q=np.mean(xc**2);num.append(n);den.append(q)
        pars[c]=dict(center=float(mu),bias=float(cfg['eta']*r.mean()),slope=float(1+n/(q+cfg['penalty'])))
    if cfg['mode']=='shared':
        for c in CATS: pars[c]['slope']=float(1+np.mean(num)/(np.mean(den)+cfg['penalty']))
    a['res']=a.Observed_DO-base(a,pars);a['res_centered']=a.res-a.groupby('Extrema_Type').res.transform('mean')
    offsets={}
    if cfg['k'] is not None:
        for (s,c),g in a.groupby(['Station_Code','Extrema_Type']):offsets[f'{s}|{c}']=float(g.res_centered.sum()/(len(g)+cfg['k']))
    return dict(category=pars,station_offsets=offsets)
def predict(d,p):
    return base(d,p['category'])+np.array([p['station_offsets'].get(f'{s}|{c}',0.) for s,c in zip(d.Station_Code,d.Extrema_Type)])
def verify_predictions(z,d,index,development,raw,state,repeats):
    years=YEARS if development else [2020]
    validate(d,years,state,repeats)
    expected=raw[(raw.State==state)&raw.Year.isin(years)][IDS+['DO']]
    h=d.merge(expected,on=IDS,how='left',validate='many_to_one')
    check(len(d.drop_duplicates(IDS))==len(expected) and h.DO.notna().all(),'Missing/unknown observation')
    np.testing.assert_allclose(h.Observed_DO,h.DO,rtol=0,atol=1e-12)
    for (year,run),g in d.groupby(['Year','Run']):
        name=f'checkpoints/dev_{index}_{year}_{run}.json' if development else f'checkpoints/final_{index}_{run}.json'
        ck=json.loads(z.read(name)); ids=pd.DataFrame(ck['ids']);ids.Station_Code=ids.Station_Code.astype(str)
        cp=ids.assign(**{k:np.asarray(ck['predictions'])[:,j] for j,k in enumerate(COLS)})
        h=g.merge(cp,on=IDS,suffixes=('','_ck'),validate='one_to_one')
        check(len(h)==len(g)==len(cp),'Checkpoint IDs mismatch')
        for k in COLS: np.testing.assert_allclose(h[k],h[k+'_ck'],rtol=0,atol=1e-12)

def controls(history,targets,year):
    check(history.Year.max()<year,'Future history')
    for name,keys,h in [('extrema mean',['Extrema_Type'],history),('station-category mean',['Station_Code','Extrema_Type'],history),('station persistence',['Station_Code','Extrema_Type'],history[history.Year==year-1])]:
        q=h.groupby(keys).Observed_DO.mean().rename('Predicted_DO').reset_index()
        g=targets[IDS+['Observed_DO']].merge(q,on=keys,validate='many_to_one')
        check(len(g)==len(targets),'Missing history baseline')
        yield name,g

def station_mse(d):
    return d.assign(sq=(d.Observed_DO-d.Predicted_DO)**2).groupby('Station_Code').sq.mean()

def run_sacre(v6,v3,out,data,state,mode):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    raw=pd.read_csv(data,dtype={'Station_Code':str});repeats=10 if mode=='FULL' else 1
    with zipfile.ZipFile(v6) as z:
        check(z.testzip() is None,'Corrupt V6 report');proto=json.loads(z.read('protocol.json'))
        check(proto['state']==state and proto['mode']==mode and proto['repeats']==repeats,'V6 scope mismatch')
        f=json.loads(z.read('frozen_selection.json'));i=f['config_index']
        dev=pd.read_csv(z.open(f'oof_config_{i}.csv'),dtype={'Station_Code':str})
        verify_predictions(z,dev,i,True,raw,state,repeats)
        # C38: same frozen grid, ordering and scoring as the prior SA-CRE study.
        ranks=[];folds=[]
        for j,cfg in enumerate(GRID):
            vals=[]
            for year in YEARS[1:]:
                h=dev[dev.Year<year];v=dev[dev.Year==year];pred=predict(v,fit(h,cfg))
                m=float(np.mean((v.Observed_DO-pred)**2));vals.append(m);folds.append(dict(Config=j,Year=year,MSE=m))
            ranks.append(dict(Config=j,CV_MSE=np.mean(vals),**cfg))
        rank=pd.DataFrame(ranks).sort_values(['CV_MSE','Config']);j=int(rank.iloc[0].Config);cfg=GRID[j];params=fit(dev,cfg)
        rank.to_csv(out/'validation_ranking.csv',index=False);pd.DataFrame(folds).to_csv(out/'validation_folds.csv',index=False)
        frozen=dict(state=state,mode=mode,base_config=f['config'],base_config_index=i,config_index=j,config=cfg,parameters=params,CV_MSE=float(rank.iloc[0].CV_MSE),retrospective_2020=True)
        (out/'frozen_selection.json').write_text(json.dumps(frozen,indent=2))
        # Selected configuration only. Test labels cannot participate in calibration.
        test=pd.read_csv(z.open(f'final_members_config_{i}.csv'),dtype={'Station_Code':str})
        verify_predictions(z,test,i,False,raw,state,repeats)
    test['Predicted_DO']=predict(test,params);test.to_csv(out/'test_predictions.csv',index=False)
    rows=[dict(State=state,Model='SA-CRE',Run=int(r),**metrics(g.Observed_DO,g.Predicted_DO)) for r,g in test.groupby('Run')]
    hist=dev.groupby(IDS,as_index=False).Observed_DO.mean();uniq=test.drop_duplicates(IDS)
    base_preds=[];dev_rows=[]
    for year in YEARS[1:]:
        for name,g in controls(hist[hist.Year<year],hist[hist.Year==year],year):
            dev_rows.append(dict(Year=year,Model=name,**metrics(g.Observed_DO,g.Predicted_DO)))
    pd.DataFrame(dev_rows).to_csv(out/'development_history_controls.csv',index=False)
    for name,g in controls(hist,uniq,2020):
        name={'extrema mean':'2016-2019 extrema mean diagnostic','station-category mean':'2016-2019 station-category mean','station persistence':'2019 station persistence'}[name]
        base_preds.append(g.assign(Model=name,Run=1))
        # The extrema mean diagnostic is already included by V7.
        if name!='2016-2019 extrema mean diagnostic':rows.append(dict(State=state,Model=name,Run=1,**metrics(g.Observed_DO,g.Predicted_DO)))
    pd.concat(base_preds,ignore_index=True).to_csv(out/'history_control_predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'test_run_metrics.csv',index=False)
    with zipfile.ZipFile(v3) as z:
        prefix='manuscript_outputs/' if mode=='FULL' else 'SMOKE_NOT_FOR_PUBLICATION/'
        names=[n for n in z.namelist() if n.endswith(prefix+'predictions.csv')]
        check(len(names)==1,'Missing/ambiguous V3 predictions')
        bp=pd.read_csv(z.open(names[0]),dtype={'Station_Code':str});bp=bp[(bp.Split=='test')&(bp.State==state)].copy()
    models=['RNN','GRU','GRU-LSTM','Bi-GRU','MLR','PR','SVR','MLP','RBFN','GRNN','DRNN','LSTM','AT-LSTM','ENS-Mean']
    check(set(models)<=set(bp.Model),'Missing benchmark predictions')
    bp=bp[bp.Model.isin(models)].assign(Model=lambda d:'V3-'+d.Model)
    pred=pd.concat([bp[IDS+['Run','Model','Observed_DO','Predicted_DO']],test.assign(Model='SA-CRE')[IDS+['Run','Model','Observed_DO','Predicted_DO']],*base_preds],ignore_index=True)
    diag=[];pairs=[];tests=[];ours=station_mse(test)
    for m,g in pred.groupby('Model'):
        for c,v in g.groupby('Extrema_Type'):
            a=v.groupby(IDS,as_index=False)[['Observed_DO','Predicted_DO']].mean()
            diag.append(dict(Model=m,Extrema_Type=c,MSE=float(np.mean((v.Observed_DO-v.Predicted_DO)**2)),Correlation_of_mean_predictions=a.Observed_DO.corr(a.Predicted_DO),N_stations=len(a)))
        if m=='SA-CRE':continue
        h=pd.concat([ours.rename('SA_CRE_MSE'),station_mse(g).rename('Comparator_MSE')],axis=1)
        check(not h.isna().any().any(),'Station mismatch');h['Difference']=h.SA_CRE_MSE-h.Comparator_MSE
        h['Comparator']=m;pairs.append(h.reset_index())
        diff=h.Difference.to_numpy();pval=1.0 if np.all(diff==0) else float(wilcoxon(diff,alternative='two-sided',method='auto').pvalue)
        tests.append(dict(Comparator=m,N_stations=len(h),Stations_improved=int((diff<0).sum()),p_raw=pval))
    pd.DataFrame(diag).to_csv(out/'extrema_diagnostics.csv',index=False);pd.concat(pairs).to_csv(out/'station_paired_mse.csv',index=False)
    tt=pd.DataFrame(tests).sort_values(['p_raw','Comparator']);tt['p_Holm']=np.minimum(1,np.maximum.accumulate(tt.p_raw.to_numpy()*np.arange(len(tt),0,-1)));tt.to_csv(out/'exploratory_wilcoxon.csv',index=False)
    (out/'NOTES.txt').write_text('SA-CRE: same 36 configurations for each region. Repeated 2020 access makes this retrospective. Historical controls use observed prior-year DO; original 4-feature benchmarks do not. Station-level Wilcoxon is exploratory; Holm correction within state over all listed comparisons. Seeds are not independent environmental observations. Fixed known stations, not unseen sites. SMOKE results are not for publication.\n')
    print('SA-CRE FROZEN:',json.dumps(frozen),flush=True)
    return pd.DataFrame(rows)
