"""C38: standalone V3 benchmarks -> V6 training -> V7 control -> SA-CRE calibration.
All three stages retain their original selection rules. Run in a fresh Python process.
2020 is retrospective. SMOKE is only an execution test. No test-based tuning.
"""
import argparse, hashlib, io, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from v7_calibration import metric, read_report
from sacre_calibration import run_sacre
from optimized_execution import Backup, benchmark_schedule, gpu_devices, launch_group, argv, device_env, environment_identity, valid_zip

BASE=Path(__file__).resolve().parent
DATA=BASE/'Ganga_River_CPCB_2013_2020.csv'
SHA='ebbdf8d833d175452860ce2defcade1564288d2a614e71178c72e393db7f6001'
V6_SHA='56ef80545a90c47ea4f8eeda5a41f222db92ad7d60c9d23139dca9643b8d0ee9'
# C36: only CLI defaults changed in V6. Completed C35/C33 reports remain valid for reuse.
LEGACY_V6_SHA='a5a52c3c47ab4fddb8c4a7626dcb280fd3e14b833f9a20739b79e7aa97b5e4b1'
STATES=['Uttar Pradesh','Bihar','West Bengal']
MODELS=['RNN','GRU','GRU-LSTM','Bi-GRU','MLR','PR','SVR','MLP','RBFN','GRNN','DRNN','LSTM','AT-LSTM','ENS-Mean']
IDS=['Station_Code','Station_Name','State','Year','Extrema_Type']
METRICS=['MSE','RMSE','R2','IA','PBIAS']

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def command(*args,env):
    print('\nRUN:',*map(str,args),flush=True)
    subprocess.run([sys.executable,'-u',*map(str,args)],env=env,check=True,cwd=BASE)

def select_entry(z,suffix):
    n=[n for n in z.namelist() if n==suffix or n.endswith('/'+suffix)]
    require(len(n)==1,'Expected one '+suffix+' in archive; found '+str(n))
    return n[0]

def verify_targets(d,state,year):
    raw=pd.read_csv(DATA,dtype={'Station_Code':str});y=raw[(raw.State==state)&(raw.Year==year)][IDS+['DO']]
    h=d.merge(y,on=IDS,how='left',validate='many_to_one');require(h.DO.notna().all(),'Unknown observation IDs')
    np.testing.assert_allclose(h.Observed_DO,h.DO,rtol=0,atol=1e-12)
    require(len(d.drop_duplicates(IDS))==len(y),'Missing environmental observations')

def benchmark_metrics(archive,state,mode):
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None,'Corrupt V3 report')
        # FULL and SMOKE reports have distinct folders. Never mix them.
        prefix='manuscript_outputs/' if mode=='FULL' else 'SMOKE_NOT_FOR_PUBLICATION/'
        p=json.loads(z.read(select_entry(z,prefix+'protocol.json')))['protocol']
        require(p['dataset_sha256']==SHA and p['mode']==mode and p['regions']==[state],'V3 dataset/state/mode mismatch')
        require(p['code_revision']=='2633da1ad2bf541e159cb5e5ccbe2e2ba1fd54f5165769bae8970ae1a66c3af1','Unexpected V3 scientific revision')
        require(p['features']==['Temperature','pH','EC','BOD'] and p['sequence_length']==2 and p['train_target_years']==list(range(2014,2019)) and p['validation_year']==2019 and p['test_year']==2020 and p['outlier_policy']=='iqr_mean','V3 protocol mismatch')
        require(hashlib.sha256(z.read(select_entry(z,prefix+'source_dataset.csv'))).hexdigest()==SHA,'Archived dataset mismatch')
        d=pd.read_csv(z.open(select_entry(z,prefix+'predictions.csv')),dtype={'Station_Code':str})
        d=d[(d.Split=='test')&(d.State==state)&d.Model.isin(MODELS)].copy()
        require(set(d.Model)==set(MODELS),'V3 models missing');require(not d.duplicated(IDS+['Model','Run']).any(),'Duplicate predictions')
        require(np.isfinite(d[['Observed_DO','Predicted_DO']]).all().all(),'Nonfinite prediction')
        rows=[]
        for m in MODELS:
            expected=p['final_repeats'][m]; g=d[d.Model==m];require(set(g.Run)==set(range(1,expected+1)),f'Wrong run count: {m}')
            for run,v in g.groupby('Run'):
                verify_targets(v,state,2020);rows.append(dict(State=state,Model=m,Run=int(run),**metric(v.Observed_DO,v.Predicted_DO)))
        r=pd.DataFrame(rows)
        old=pd.read_csv(z.open(select_entry(z,prefix+'run_metrics.csv')));old=old[(old.Split=='test')&(old.State==state)&old.Model.isin(MODELS)]
        h=r.merge(old,on=['State','Model','Run'],suffixes=('','_saved'),validate='one_to_one');require(len(h)==len(r)==len(old),'V3 run metric mismatch')
        for k in METRICS: np.testing.assert_allclose(h[k],h[k+'_saved'],rtol=1e-10,atol=1e-10)
        return r.assign(Dataset_SHA256=SHA)

def unwrap_v6(src,dest,state,mode):
    # Copy the exact selected report, not any untrusted extracted paths.
    with zipfile.ZipFile(src) as outer:
        require(outer.testzip() is None,'Corrupt V6 input ZIP')
        if 'protocol.json' in outer.namelist(): payload=Path(src).read_bytes()
        else:
            suffix=f'C33_v6_1_{state.lower().replace(" ","_")}_{mode.lower()}_report_bundle.zip'
            entry=select_entry(outer,suffix);payload=outer.read(entry)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        require(z.testzip() is None,'Corrupt V6 report'); p=json.loads(z.read('protocol.json'))
        require(p['version']=='C33_v6_1' and p['source_code'] in (V6_SHA, LEGACY_V6_SHA) and p['dataset_sha']==SHA and p['state']==state and p['mode']==mode,'V6 protocol mismatch')
        f=json.loads(z.read('frozen_selection.json')); i=f['config_index']
        for year,g in pd.read_csv(z.open(f'oof_config_{i}.csv'),dtype={'Station_Code':str}).groupby('Year'): verify_targets(g,state,int(year))
        verify_targets(pd.read_csv(z.open(f'final_members_config_{i}.csv'),dtype={'Station_Code':str}),state,2020)
    dest.write_bytes(payload)

def run_one(a,state,env):
    slug=state.lower().replace(' ','_');root=Path(a.output).resolve()/f'C38_sacre_optimized_{slug}_{a.mode.lower()}';root.mkdir(parents=True,exist_ok=True)
    # C37: only one orchestrator may write a given project directory.
    import fcntl
    lock=(root.parent/(root.name+'.lock')).open('a')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError('Another process is writing this experiment')
    require(not (root/'complete_report.zip').exists(),'Completed report already exists; choose a new output root to run again.')
    backup=Backup(root,os.environ.get('GANGA_C37_PRIVATE_BACKUP',''),os.environ.get('GANGA_C37_PRIVATE_CONFIRMED')=='1')
    if a.restore_backup: backup.restore(Path(a.restore_backup).resolve())
    elif a.restore_remote:
        require(backup.handle,'Remote restore needs configured private backup handle')
        import kagglehub
        remote=Path(kagglehub.dataset_download(backup.handle,force_download=True)); files=list(remote.rglob(backup.path.name))
        require(len(files)==1,'Expected exactly one matching backup ZIP');backup.restore(files[0])
    devices,gate=(['0'],{'status':'report reuse only'}) if a.reuse_v3 and a.reuse_v6 else gpu_devices(state,env,root,a.allow_cpu_smoke,a.test_cpu_workers)
    print('C38 EXECUTION PLAN:',devices,gate,flush=True)
    plan_path=root/'execution_plan.json';identity=environment_identity(devices,a.allow_cpu_smoke) if not(a.reuse_v3 and a.reuse_v6) else {'reuse_only':True}
    plan=dict(devices=devices,gate=gate,environment=identity)
    if plan_path.is_file():
        prior=json.loads(plan_path.read_text())
        require(prior['devices']==devices and prior['environment']==identity,'Resume requires same execution device plan and software/driver environment; preserve existing checkpoints and restore matching runtime.')
    else:
        tmp=plan_path.with_suffix('.tmp');tmp.write_text(json.dumps(plan,indent=2));tmp.replace(plan_path)
    # V3 is independently run or verified from a user-supplied archive. No inherited metric table is trusted.
    v3=Path(a.reuse_v3).resolve() if a.reuse_v3 else root/'benchmarks'/'Ganga_DO_experiments'/f'oneclick_v3_l2_{slug}_{a.mode.lower()}_iqr_mean_report_bundle.zip'
    if not a.reuse_v3 and not valid_zip(v3):
        e=env.copy();e.pop('GANGA_OUTPUT_DIR',None);e['GANGA_DATA_SOURCE']=str(DATA)
        benchmark_schedule(root,state,a.mode,e,devices,backup,a.allow_cpu_smoke)
    ref=benchmark_metrics(v3,state,a.mode);ref.to_csv(root/'verified_v3_run_metrics.csv',index=False)
    # V6 source is byte-identical; separate Python process avoids GPU runtime reinitialization.
    existing_v6=root/'training'/f'C33_v6_1_{slug}_{a.mode.lower()}_report_bundle.zip'
    if a.reuse_v6: src=Path(a.reuse_v6).resolve()
    elif valid_zip(existing_v6) and not a.restore_v6: src=existing_v6
    else:
        args=['--state',state,'--mode',a.mode,'--data',DATA,'--reference',root/'verified_v3_run_metrics.csv','--output',root/'training']
        if a.allow_cpu_smoke:args+=['--cpu']
        if a.restore_v6:
            with zipfile.ZipFile(a.restore_v6) as snapshot:
                sp=json.loads(snapshot.read('protocol.json'))
                require(sp['source_code']==V6_SHA and sp['state']==state and sp['mode']==a.mode,'Restore requires matching C36 V6 checkpoint snapshot; older completed reports can be reused instead.')
            args+=['--restore-zip',Path(a.restore_v6).resolve()]
        launch_group([(argv('optimized_execution.py','v6-parent',*args,'--devices',json.dumps(devices)),device_env(env,devices[0]))],backup.save)
        backup.save(force=True)
        src=root/'training'/f'C33_v6_1_{slug}_{a.mode.lower()}_report_bundle.zip'
    v6=root/'verified_v6_report.zip';unwrap_v6(src,v6,state,a.mode)
    # Always refit calibration on development OOF predictions only; do not search 2020.
    # New output directory allows safe reruns after partial failures without overwriting reports.
    cal=Path(tempfile.mkdtemp(prefix='calibration_',dir=root));cal.rmdir()
    read_report(v6,cal,expected_mode=a.mode)
    # Recalculate and join V3 benchmarks with V6 and V7. Do not trust inherited V3 numbers.
    with zipfile.ZipFile(v6) as z:
        r6=pd.read_csv(z.open('test_run_metrics.csv'));r6=r6[~r6.Model.str.startswith('V3-')]
    # C38: no new recurrent fits; use the same selected OOF and final predictions.
    sa=Path(tempfile.mkdtemp(prefix='sacre_',dir=root));sa.rmdir()
    r8=run_sacre(v6,v3,sa,DATA,state,a.mode)
    r7=pd.read_csv(cal/'test_run_metrics.csv'); allrun=pd.concat([ref.drop(columns='Dataset_SHA256').assign(Model=lambda d:'V3-'+d.Model),r6,r7,r8],ignore_index=True)
    allrun.to_csv(root/'all_run_metrics.csv',index=False)
    comp=allrun.groupby(['State','Model'])[METRICS].agg(['mean','std']);comp.columns=['_'.join(c) for c in comp.columns];comp=comp.reset_index()
    hist=pd.read_csv(cal/'matched_history_diagnostic.csv').drop(columns=['development_years','calibration_selection_used']);comp=pd.concat([comp,hist],ignore_index=True).sort_values('MSE_mean');comp.to_csv(root/'test_comparison.csv',index=False)
    meta=dict(state=state,mode=a.mode,execution_plan=gate,scheduled_devices=devices,retrospective_2020=True,source_dataset_sha256=SHA,v3_archive_sha256=sha(v3),v6_archive_sha256=sha(v6),calibration_directory=cal.name,sacre_directory=sa.name,proposed_model='SA-CRE',source_hashes={p.name:sha(p) for p in BASE.glob('*.py')},execution_environment=identity,comparison='V3 independently tuned benchmarks, V6/V7 ablations, SA-CRE 36-candidate temporal calibration, and history controls')
    (root/'run_manifest.json').write_text(json.dumps(meta,indent=2))
    # Archive verified source reports as well as the combined results and selected parameters.
    tmp=root/'complete_report.tmp';dest=root/'complete_report.zip'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(v3,'source_reports/v3_report.zip');z.write(v6,'source_reports/v6_report.zip')
        for n in ['verified_v3_run_metrics.csv','all_run_metrics.csv','test_comparison.csv','run_manifest.json','execution_plan.json']:z.write(root/n,n)
        for f in sorted(cal.iterdir()):
            if f.is_file(): z.write(f,'v7_calibration/'+f.name)
        for f in sorted(sa.iterdir()):
            if f.is_file(): z.write(f,'sacre_calibration/'+f.name)
        # C38: reviewer report contains exact executable sources and data.
        for f in sorted(BASE.glob('*.py')): z.write(f,'source_code/'+f.name)
        z.write(DATA,'source_code/'+DATA.name)
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'Corrupt final ZIP')
    tmp.replace(dest);backup.save(force=True,complete=True);print('\n'+('SMOKE NOT FOR PUBLICATION' if a.mode=='SMOKE' else 'RETROSPECTIVE 2020')+'\n'+comp.to_string(index=False),flush=True);print('COMPLETE REPORT:',dest,flush=True)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',choices=STATES,required=True);p.add_argument('--mode',choices=['SMOKE','FULL'],required=True);p.add_argument('--output',default='Ganga_DO_experiments');p.add_argument('--reuse-v3',default='');p.add_argument('--reuse-v6',default='');p.add_argument('--restore-v6',default='');p.add_argument('--allow-cpu-smoke',action='store_true');p.add_argument('--test-cpu-workers',action='store_true',help=argparse.SUPPRESS);p.add_argument('--restore-backup',default='');p.add_argument('--restore-remote',action='store_true');p.add_argument('--single-gpu',action='store_true');a=p.parse_args(argv)
    require(not a.test_cpu_workers or a.allow_cpu_smoke,'Test workers require CPU SMOKE');require(sum(bool(x) for x in (a.restore_backup,a.restore_remote,a.restore_v6))<=1,'Choose only one restore source')
    require(sha(DATA)==SHA and sha(BASE/'diversity_recurrent.py')==V6_SHA,'Source file identity mismatch');require(not(a.allow_cpu_smoke and a.mode=='FULL'),'GPU required for fresh FULL training');require(not(a.restore_v6 and a.reuse_v6),'Choose restore OR completed V6 report')
    env=os.environ.copy();env['GANGA_ORIGINAL_CUDA_VISIBLE']=env.get('CUDA_VISIBLE_DEVICES','');env['GANGA_SINGLE_GPU']='1' if a.single_gpu else '0';env['KERAS_BACKEND']='tensorflow' if not a.allow_cpu_smoke else env.get('KERAS_BACKEND','tensorflow');env['GANGA_REQUIRE_GPU']='0' if a.allow_cpu_smoke else '1';env['TF_FORCE_GPU_ALLOW_GROWTH']='true';env['CUDA_VISIBLE_DEVICES']='0' if not a.allow_cpu_smoke else env.get('CUDA_VISIBLE_DEVICES','');env['MPLBACKEND']='Agg'
    print(f'C38 EFFECTIVE CONFIGURATION: {a.state} | {a.mode} | GPU required: {not a.allow_cpu_smoke}',flush=True)
    run_one(a,a.state,env)

if __name__=='__main__':main()
