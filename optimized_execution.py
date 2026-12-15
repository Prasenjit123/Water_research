"""C37 execution-only scheduler. No model, objective, seed or selection changes.
Independent single-device jobs; atomic, disjoint checkpoints; one report writer.
"""
import argparse, copy, hashlib, json, os, shutil, signal, subprocess, sys, tempfile, time, zipfile
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

BASE=Path(__file__).resolve().parent

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def argv(script,*args): return [sys.executable,'-u',str(BASE/script),*map(str,args)]

def device_env(env,device):
    e=env.copy();e['CUDA_VISIBLE_DEVICES']=device
    e.pop('GANGA_OUTPUT_DIR',None);e.pop('GANGA_V6_PRIVATE_BACKUP',None);e.pop('GANGA_V6_PRIVATE_CONFIRMED',None)
    return e

def launch_group(jobs,tick=None,new_session=True):
    """All workers must exit successfully before any reduction/selection starts."""
    children=[]
    try:
        for cmd,env in jobs:
            print('EXEC',env.get('CUDA_VISIBLE_DEVICES'),*cmd,flush=True)
            children.append(subprocess.Popen(cmd,cwd=BASE,env=env,start_new_session=new_session))
        while True:
            codes=[p.poll() for p in children]
            if any(c is not None and c!=0 for c in codes): raise RuntimeError(f'Worker failed: {codes}')
            if all(c==0 for c in codes): break
            if tick: tick()
            time.sleep(1)
    except BaseException:
        for p in children:
            if p.poll() is None:
                try:
                    if new_session: os.killpg(p.pid,signal.SIGTERM)
                    else: p.terminate()
                except ProcessLookupError: pass
        for p in children:
            try: p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if new_session: os.killpg(p.pid,signal.SIGKILL)
                else: p.kill()
                p.wait()
        raise

class Backup:
    """Single-writer, atomic snapshots of BOTH stages, with optional private dataset versions."""
    def __init__(self,root,handle='',confirmed=False,interval=1800):
        self.root=Path(root);self.path=self.root.with_name(self.root.name+'_checkpoint_snapshot.zip')
        self.handle=handle;self.interval=interval;self.last=0;self.last_count=-1;self.upload_pending=False;self.last_remote=-1e12
        require(not handle or confirmed,'Confirm dedicated PRIVATE Kaggle dataset before backup')
        if handle: require(handle.endswith('/'+self.root.name.lower().replace('_','-')),'Use a dedicated backup handle ending in /'+self.root.name.lower().replace('_','-'))
    def files(self,complete=False):
        # Capture protocol/freeze presence BEFORE listing checkpoints. A freeze is only
        # included if already published; all its immutable prerequisites then exist.
        plan=self.root/'execution_plan.json'
        if plan.is_file():yield plan
        for stage in ('benchmarks','training'):
            stage_root=self.root/stage
            for protocol in sorted(stage_root.rglob('protocol.json')):
                project=protocol.parent
                # Ignore report copies; canonical training roots only.
                if (stage=='benchmarks' and project.parent.name!='Ganga_DO_experiments') or (stage=='training' and project.parent!=stage_root):continue
                freeze=project/'frozen_selection.json'; include_frozen=freeze.is_file()
                yield protocol
                source=project/'source_dataset.csv'
                if source.is_file():yield source
                if include_frozen:yield freeze
                for folder in ('search','final','checkpoints'):
                    # Never snapshot final fits without the frozen selection that authorizes them.
                    if folder=='final' and not include_frozen:continue
                    for f in sorted((project/folder).rglob('*.json')):
                        if f.is_file() and not f.is_symlink():
                            if folder=='checkpoints' and f.name.startswith('final_') and not include_frozen:continue
                            yield f
        if complete:yield self.root/'complete_report.zip'
    def save(self,force=False,complete=False):
        now=time.monotonic()
        if not force and now-self.last<self.interval:return
        files=list(self.files(complete)); count=len(files)
        if not files:return
        if not force and count==self.last_count and not self.upload_pending:
            self.last=now;return
        tmp=self.path.with_suffix('.tmp'); entries={}
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for f in files:
                # Atomic checkpoint rename guarantees a complete byte sequence; verify on restore.
                payload=f.read_bytes(); rel=f.relative_to(self.root).as_posix(); entries[rel]=hashlib.sha256(payload).hexdigest();z.writestr(rel,payload)
            z.writestr('backup_manifest.json',json.dumps(dict(run=self.root.name,files=entries,complete=complete),sort_keys=True))
        with zipfile.ZipFile(tmp) as z: require(z.testzip() is None,'Corrupt backup')
        os.replace(tmp,self.path);self.last=now;self.last_count=count
        print('C37 SNAPSHOT:',count,'files',self.path,flush=True)
        if self.handle and (complete or now-self.last_remote>=self.interval):
            self.last_remote=now
            try:
                import kagglehub
                with tempfile.TemporaryDirectory() as td:
                    shutil.copy2(self.path,Path(td)/self.path.name)
                    kagglehub.dataset_upload(self.handle,td,version_notes=f'{self.root.name}: {count} checkpoint files')
                self.upload_pending=False
                print('REMOTE UPLOAD RETURNED SUCCESS; verify dataset version:',self.handle,flush=True)
            except Exception as exc:
                self.upload_pending=True; print('REMOTE BACKUP FAILED; LOCAL SNAPSHOT ONLY:',type(exc).__name__,str(exc),flush=True)
                if complete: print('Download final report immediately; remote preservation not confirmed.',flush=True)
    def restore(self,path):
        require(not self.root.exists() or not any(self.root.iterdir()),'Restore requires an empty C37 run directory')
        with zipfile.ZipFile(path) as z:
            require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'Invalid snapshot archive')
            m=json.loads(z.read('backup_manifest.json'));require(m['run']==self.root.name,'Backup state/mode mismatch')
            require(set(z.namelist())==set(m['files'])|{'backup_manifest.json'},'Unexpected backup members')
            for name,h in m['files'].items():
                p=Path(name);require(not p.is_absolute() and '..' not in p.parts and (p.parts[0] in ('benchmarks','training') or name in ('complete_report.zip','execution_plan.json')),'Unsafe backup path')
                require(hashlib.sha256(z.read(name)).hexdigest()==h,'Backup member hash mismatch')
            require(not m['complete'],'Completed backup: extract/download complete_report.zip rather than retrain')
            for name in m['files']:
                f=self.root/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(z.read(name))
        print('RESTORED',len(m['files']),'files',flush=True)

def benchmark_root(root,state,mode):
    return root/'benchmarks'/'Ganga_DO_experiments'/f'oneclick_v3_l2_{state.lower().replace(" ","_")}_{mode.lower()}_iqr_mean'

def benchmark_schedule(root,state,mode,env,devices,backup,cpu=False):
    canonical=benchmark_root(root,state,mode); base=['--state',state,'--mode',mode]
    if cpu:base+=['--cpu']
    e0=device_env(env,devices[0]);e0['GANGA_DATA_SOURCE']=str(BASE/'Ganga_River_CPCB_2013_2020.csv')
    if len(devices)==1:
        launch_group([(argv('benchmark_v3.py',*base,'--work-dir',root/'benchmarks'),e0)],backup.save);backup.save(force=True);return
    # Private worker preparation paths: no shared preprocessing, selection or report writes.
    launch_group([(argv('benchmark_v3.py',*base,'--work-dir',root/'benchmarks','--phase','init'),e0)],backup.save)
    for phase in ('search','final'):
        if phase=='final':
            launch_group([(argv('benchmark_v3.py',*base,'--work-dir',root/'benchmarks','--phase','select'),e0)],backup.save)
            backup.save(force=True)
        with tempfile.TemporaryDirectory(prefix='c37_benchmark_workers_') as td:
            jobs=[]
            for i,dev in enumerate(devices):
                e=device_env(env,dev);e['GANGA_DATA_SOURCE']=e0['GANGA_DATA_SOURCE']
                jobs.append((argv('benchmark_v3.py',*base,'--work-dir',Path(td)/str(i),'--phase',phase,'--shared-dir',canonical,'--shard',i,'--shards',len(devices)),e))
            launch_group(jobs,backup.save)
        backup.save(force=True)
    launch_group([(argv('benchmark_v3.py',*base,'--work-dir',root/'benchmarks','--phase','report'),e0)],backup.save)
    backup.save(force=True)

def cache_prepare(d):
    original=d.prepare;cache={};refs={}
    def cached(raw,state,train_end,eval_year):
        key=(id(raw),state,train_end,eval_year)
        if key not in cache:
            refs[id(raw)]=raw;cache[key]=original(raw,state,train_end,eval_year)
        # Fresh copies preserve the input mutation behavior of original prepare().
        return copy.deepcopy(cache[key])
    d.prepare=cached
    return cache

def v6_worker(a):
    import diversity_recurrent as d
    runtime=d.setup(require_gpu=not a.cpu);raw=d.load_data(a.data);dev=raw[raw.Year<=2019].copy();cache_prepare(d)
    out=Path(a.project);p=json.loads((out/'protocol.json').read_text());pid=d.digest(p)
    require(p['source_code']==sha(d.__file__) and p['dataset_sha']==d.EXPECTED_SHA and p['runtime']==runtime,'V6 worker protocol/runtime mismatch')
    require(p['state']==a.state and p['mode']==a.mode,'V6 worker scope mismatch')
    d.snapshot=lambda *args,**kw:None # parent alone writes snapshot archives
    cfgs=p['configs'];repeats=p['repeats'];smoke=a.mode=='SMOKE'
    if a.phase=='dev':
        tasks=[(i,y,r) for i in range(len(cfgs)) for y in d.YEARS for r in range(1,repeats+1)]
        for k,(i,y,r) in enumerate(tasks):
            if k%a.shards==a.shard:d.run_fit(dev,a.state,y-1,y,cfgs[i],42+r-1,r,smoke,out/'checkpoints'/f'dev_{i}_{y}_{r}.json',pid)
    else:
        f=json.loads((out/'frozen_selection.json').read_text());require(f['protocol_id']==pid,'V6 final phase not frozen')
        tasks=[(i,r) for i in sorted({f['config_index'],f['ablation_index']}) for r in range(1,repeats+1)]
        for k,(i,r) in enumerate(tasks):
            if k%a.shards==a.shard:d.run_fit(raw,a.state,2018,2020,cfgs[i],1042+r-1,r,smoke,out/'checkpoints'/f'final_{i}_{r}.json',pid)

def v6_parent(a):
    import diversity_recurrent as d
    if a.restore_zip:d.restore(a.restore_zip,Path(a.output)/f'{d.VERSION}_{a.state.lower().replace(" ","_")}_{a.mode.lower()}')
    runtime=d.setup(require_gpu=not a.cpu);raw=d.load_data(a.data);cache_prepare(d)
    original=d.run_fit;dispatched=set();devices=json.loads(a.devices)
    def scheduled(raw,state,train_end,eval_year,cfg,seed,run,smoke,path,protocol_id):
        phase='dev' if eval_year<2020 else 'final'
        if len(devices)>1 and phase not in dispatched:
            jobs=[]
            for i,device in enumerate(devices):
                cmd=argv('optimized_execution.py','v6-worker','--state',state,'--mode',a.mode,'--data',a.data,'--project',path.parent.parent,'--phase',phase,'--shard',i,'--shards',len(devices),*(['--cpu'] if a.cpu else []))
                jobs.append((cmd,device_env(os.environ,device)))
            launch_group(jobs,new_session=False);dispatched.add(phase)
        if len(devices)>1:require(path.is_file(),'Missing scheduled V6 checkpoint')
        return original(raw,state,train_end,eval_year,cfg,seed,run,smoke,path,protocol_id)
    d.run_fit=scheduled
    d.run_state(raw,a.state,a.output,a.mode,runtime,a.reference)

def probe(a):
    # Representative SMOKE validation-only fits: all thirteen benchmark architectures,
    # plus the joint four-member model. Never read 2020 labels for numerical gate decisions.
    out=Path(a.project);out.mkdir(parents=True,exist_ok=True)
    e=os.environ.copy();e['GANGA_DATA_SOURCE']=str(BASE/'Ganga_River_CPCB_2013_2020.csv')
    subprocess.run(argv('benchmark_v3.py','--state',a.state,'--mode','SMOKE','--work-dir',out/'bench','--phase','probe','--probe-output',out/'probe_benchmark.json',*(['--cpu'] if a.cpu else [])),env=e,check=True,cwd=BASE)
    import diversity_recurrent as d
    runtime=d.setup(not a.cpu);raw=d.load_data(BASE/'Ganga_River_CPCB_2013_2020.csv');dev=raw[raw.Year<=2019].copy();d.snapshot=lambda *args,**kw:None
    p=out/'joint.json';d.run_fit(dev,a.state,2015,2016,dict(h=4,batch=8,beta=.25,epochs=2),42,1,True,p,'numerical-probe')
    obj=json.loads(p.read_text());obj.pop('seconds',None);obj['runtime']=runtime
    p.write_text(json.dumps(obj,sort_keys=True))

def gpu_devices(state,env,root,cpu=False,test_cpu_workers=False):
    if cpu:return (['',''] if test_cpu_workers else ['']),{'status':'CPU SMOKE test only; no GPU validation'}
    if env.get('GANGA_SINGLE_GPU')=='1':return ['0'],{'status':'single-GPU reproducibility mode requested'}
    try:
        names=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip().splitlines()
    except (OSError,subprocess.SubprocessError):return ['0'],{'status':'could not enumerate second GPU; single-GPU only'}
    if len(names)<2 or names[0]!=names[1]:return ['0'],{'status':'fewer than two matching GPUs; single-GPU only','devices':names}
    # The C36 notebook convention is physical device 0. Restrict to ordinary Kaggle indices 0,1.
    visible=env.get('GANGA_ORIGINAL_CUDA_VISIBLE','')
    if visible and visible not in ('0,1','0,1,2,3'):return ['0'],{'status':'nonstandard CUDA visibility; single-GPU only','devices':names}
    try:
        with tempfile.TemporaryDirectory(prefix='c37_gpu_gate_') as td:
            def job(label,device):return (argv('optimized_execution.py','probe','--state',state,'--mode','SMOKE','--project',Path(td)/label),device_env(env,device))
            launch_group([job('serial','0')]);launch_group([job('parallel0','0'),job('parallel1','1')])
            for name in ('probe_benchmark.json','joint.json'):
                values=[json.loads((Path(td)/label/name).read_text()) for label in ('serial','parallel0','parallel1')]
                require(values[0]==values[1]==values[2],f'Exact numerical preflight differs: {name}')
        result={'status':'exact SMOKE preflight passed, not proof of FULL equivalence','devices':names[:2]};return ['0','1'],result
    except (RuntimeError,subprocess.SubprocessError,OSError,ValueError) as exc:
        print('C37 dual GPU preflight did not pass; using GPU0 only:',exc,flush=True)
        return ['0'],{'status':'preflight failed; single GPU fallback','reason':str(exc),'devices':names[:2]}

def environment_identity(devices,cpu=False):
    packages={}
    for name in ('keras','tensorflow','torch','numpy','pandas','scikit-learn','scipy'):
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    identity=dict(python=sys.version,packages=packages,cpu=cpu)
    if not cpu:
        try:
            lines=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip().splitlines()
            identity['gpu_types_and_driver']=[lines[int(d)] for d in devices]
        except (OSError,subprocess.SubprocessError,ValueError,IndexError):identity['gpu_types_and_driver']='unavailable'
    return identity

def valid_zip(path):
    if not Path(path).is_file():return False
    try:
        with zipfile.ZipFile(path) as z:return z.testzip() is None
    except (OSError,zipfile.BadZipFile):return False

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['probe','v6-parent','v6-worker']);p.add_argument('--state',required=True);p.add_argument('--mode',required=True);p.add_argument('--data',default=str(BASE/'Ganga_River_CPCB_2013_2020.csv'));p.add_argument('--project',default='');p.add_argument('--phase',choices=['dev','final']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--cpu',action='store_true');p.add_argument('--devices',default='["0"]');p.add_argument('--output',default='');p.add_argument('--reference',default='');p.add_argument('--restore-zip',default='');a=p.parse_args()
    require(not(a.cpu and a.mode!='SMOKE'),'CPU only allowed for SMOKE')
    {'probe':probe,'v6-parent':v6_parent,'v6-worker':v6_worker}[a.action](a)

if __name__=='__main__':main()
