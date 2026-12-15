#!/usr/bin/env python3
"""Ganges DO C28 workstation runner; same executable cells as notebook."""
import argparse, os
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--state', choices=['Uttar Pradesh','Bihar','West Bengal'], required=True)
parser.add_argument('--mode', choices=['SMOKE','FULL'], required=True)
parser.add_argument('--work-dir', help='Persistent results directory (default: current directory)')
parser.add_argument('--cpu', action='store_true', help='Explicitly allow CPU execution')
# C37: internal scheduling flags, supplied only by the orchestrator.
parser.add_argument('--phase', choices=['both','init','search','select','final','report','probe'], default='both')
parser.add_argument('--shared-dir', default='')
parser.add_argument('--shard', type=int, default=0)
parser.add_argument('--shards', type=int, default=1)
parser.add_argument('--probe-output', default='')
args = parser.parse_args()
if not (0 <= args.shard < args.shards): raise ValueError('Invalid shard')
if args.phase in ('search','final') and not args.shared_dir: raise ValueError('Worker needs shared directory')
# C36: state and mode are mandatory arguments from the master configuration.
# No fallback state or experiment mode; environment variables cannot override them.
SELECT_STATE = args.state
SELECT_MODE = args.mode
REQUIRE_GPU = not args.cpu
if args.work_dir: os.environ['GANGA_WORK_DIR'] = args.work_dir
os.environ.setdefault('MPLBACKEND', 'Agg')

# Workstation: use the current notebook directory or a user-specified persistent directory.
# Example: GANGA_WORK_DIR=/home/user/research or a local Windows path when using CPU.
WORKSTATION_ROOT = Path(os.environ.get('GANGA_WORK_DIR', str(Path.cwd()))).expanduser().resolve()
WORKSTATION_ROOT.mkdir(parents=True, exist_ok=True)
PACKAGE_ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
BUNDLED_DATA = PACKAGE_ROOT / 'Ganga_River_CPCB_2013_2020.csv'
# Do not silently switch Keras backends. An explicit non-TensorFlow backend is allowed
# only for a CPU SMOKE compatibility check, never a FULL workstation experiment.
os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
if os.environ['KERAS_BACKEND'] != 'tensorflow' and (SELECT_MODE != 'SMOKE' or REQUIRE_GPU):
    raise RuntimeError('Use the TensorFlow backend for GPU or FULL experiments. Restart with KERAS_BACKEND=tensorflow.')
print('Selected:', SELECT_STATE, '|', SELECT_MODE)
print('GPU required:', REQUIRE_GPU)
print('Output base:', WORKSTATION_ROOT/'Ganga_DO_experiments')

# %% notebook cell 2
# CHANGE C01: Use one Keras 3 API throughout, not mixed keras/tf.keras imports.
# C28: Workstation environment must already contain the required dependencies.
import os
import json
import hashlib
import platform
from pathlib import Path
from itertools import product
from dataclasses import dataclass
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel
from scipy.special import softmax
# C28: Do not silently switch backend or upgrade dependencies.
try:
    import keras
except ModuleNotFoundError as exc:
    raise RuntimeError('Keras or its backend is missing. Install the workstation requirements in the active Python environment; restart the kernel after installation.') from exc
from keras import layers, ops
from IPython.display import display

if int(keras.__version__.split('.')[0]) < 3:
    raise RuntimeError('Keras 3 is required. Use the workstation requirements file.')
print('Python:', platform.python_version(), '| Keras:', keras.__version__, '| backend:', keras.backend.backend())
print('NumPy:', np.__version__, '| pandas:', pd.__version__, '| sklearn:', version('scikit-learn'))
if keras.backend.backend() != os.environ['KERAS_BACKEND']:
    raise RuntimeError('Keras was imported with a different backend. Restart the kernel before running.')
if keras.backend.backend() == 'tensorflow':
    import tensorflow as tf
    print('TensorFlow:', tf.__version__)
    gpus = tf.config.list_physical_devices('GPU')
    print('GPU devices:', gpus)
    if REQUIRE_GPU and not gpus:
        raise RuntimeError('No TensorFlow GPU detected. Check nvidia-smi and the Linux/WSL2 CUDA environment. Set REQUIRE_GPU=False only for intentional CPU execution.')
    # Test allocation/placement before starting any fits; do not change model operations.
    if gpus:
        with tf.device('/GPU:0'):
            probe = tf.matmul(tf.ones((2,2)), tf.ones((2,2)))
        if REQUIRE_GPU and 'GPU:' not in probe.device.upper():
            raise RuntimeError('TensorFlow GPU placement check failed.')
        print('GPU computation check:', probe.device, '|', probe.numpy().tolist())
    else:
        print('Intentional CPU execution.')
    # CHANGE C02: request deterministic execution where supported; seed each run separately.
    tf.config.experimental.enable_op_determinism()

# %% notebook cell 4
DATA_URL = 'https://raw.githubusercontent.com/Prasenjit123/Water_research/refs/heads/main/Ganga_River_CPCB_2013_2020.csv'
# CHANGE C03: Explicit override for an uploaded/local source CSV; no silent fallback to old data.
# C28: Prefer the bundled, previously verified source file; otherwise use the authoritative URL.
DATA_SOURCE = os.environ.get('GANGA_DATA_SOURCE', str(BUNDLED_DATA) if BUNDLED_DATA.is_file() else DATA_URL)
RUN_MODE = SELECT_MODE  # From the experiment selection cell
ALL_REGIONS = ['Uttar Pradesh', 'Bihar', 'West Bengal']
# 🔴 C26: Scope fixed before any validation/test inference. ALL_REGIONS validates the source.
if SELECT_STATE not in ALL_REGIONS + ['All three states']: raise ValueError('Invalid state selection')
REGIONS = ALL_REGIONS.copy() if SELECT_STATE=='All three states' else [SELECT_STATE]
SCOPE = 'all_states' if len(REGIONS)==3 else REGIONS[0].replace(' ','_').lower()
assert REGIONS and len(REGIONS)==len(set(REGIONS)) and set(REGIONS)<=set(ALL_REGIONS)
INCLUDE_EXPLORATORY = False  # Retain all original models; separate from manuscript comparison.
# Original four predictors retained; TC is inspected descriptively, not automatically selected.
FEATURES = ['Temperature', 'pH', 'EC', 'BOD']
ALL_PARAMS = FEATURES + ['TC', 'DO']
TRAIN_YEARS = list(range(2013, 2019))
VAL_YEAR, TEST_YEAR = 2019, 2020
# 🔴 CHANGE C25: Fixed length, not a tuned hyperparameter. Each target uses the
# previous and current year of the SAME station and extrema type, oldest first.
SEQUENCE_LENGTH = 2
TRAIN_TARGET_YEARS = TRAIN_YEARS[SEQUENCE_LENGTH-1:]
assert SEQUENCE_LENGTH == 2
# CHANGE C04: Keep the original IQR mean-replacement method, but fit on training only.
# Switch to 'none' for a separate, predeclared sensitivity analysis; do not choose by test score.
OUTLIER_POLICY = 'iqr_mean'  # 'iqr_mean' or 'none'
BDL_VALUE = 0.0  # Lower-bound numerical approximation, not measured zero.
BASE_SEED = 42
DROPOUT = 0.1
LEARNING_RATE = 0.01
PATIENCE = 10
PROPOSED = ['RNN', 'GRU', 'GRU-LSTM', 'Bi-GRU']
BASELINES = ['MLR', 'PR', 'SVR', 'MLP', 'RBFN', 'GRNN', 'DRNN', 'LSTM', 'AT-LSTM']
EXPLORATORY = ['LSTM-RNN', '1D-CNN', 'Bi-GRU-LSTM']
MODEL_NAMES = PROPOSED + BASELINES + (EXPLORATORY if INCLUDE_EXPLORATORY else [])
# CHANGE C15: Fit only MODEL_NAMES; ENS-Mean is derived, not independently trained.
ENSEMBLE = 'ENS-Mean'
CANDIDATES = PROPOSED + [ENSEMBLE]
EVALUATED_MODELS = MODEL_NAMES + [ENSEMBLE]
ENSEMBLE_CONFIG = {'members': PROPOSED.copy(), 'weights': [0.25]*4}  # fixed a priori
NEURAL = set(PROPOSED + ['DRNN', 'LSTM', 'AT-LSTM'] + EXPLORATORY)
if RUN_MODE not in {'FULL', 'SMOKE'}:
    raise ValueError('RUN_MODE must be FULL or SMOKE')
if OUTLIER_POLICY not in {'iqr_mean', 'none'}:
    raise ValueError('Unsupported outlier policy')
SMOKE = RUN_MODE == 'SMOKE'
H_VALUES = [4] if SMOKE else [50, 75, 100, 125, 150, 175, 200]
BATCH_SIZES = [8] if SMOKE else [8, 16, 32]
SEARCH_REPEATS = 1 if SMOKE else 10
FINAL_REPEATS = 1 if SMOKE else 10
MLP_REPEATS = 1 if SMOKE else 20
MAX_EPOCHS = 2 if SMOKE else 2000
CNN_EPOCHS = 2 if SMOKE else 100
MLP_MAX_ITER = 5 if SMOKE else 2000
# CHANGE C17: Stable project directory across different model/state selections.
# C28: Persistent workstation filesystem. One writer per project.
# C26: Automatically search, freeze and test all methods for the selected scope.
STAGE = 'BOTH'
WORK_REGIONS = REGIONS.copy()
WORK_MODELS = MODEL_NAMES.copy()
# CHANGE C28: Local output path, without Drive or OAuth.
base_dir = WORKSTATION_ROOT / 'Ganga_DO_experiments'
OUT_DIR = Path(os.environ.get('GANGA_OUTPUT_DIR', str(base_dir/f'oneclick_v3_l2_{SCOPE}_{RUN_MODE.lower()}_{OUTLIER_POLICY}')))
OUT_DIR.mkdir(parents=True, exist_ok=True)
assert STAGE in ('SEARCH','FINAL','BOTH','STATUS')
assert len(WORK_REGIONS)==len(set(WORK_REGIONS)) and set(WORK_REGIONS)==set(REGIONS)
assert len(WORK_MODELS)==len(set(WORK_MODELS)) and set(WORK_MODELS)<=set(MODEL_NAMES)
print('Mode:',RUN_MODE,'| Stage:',STAGE,'| Output:',OUT_DIR)
if SMOKE: print('SMOKE: execution check only, NOT manuscript results.')

CODE_REVISION = '2633da1ad2bf541e159cb5e5ccbe2e2ba1fd54f5165769bae8970ae1a66c3af1'

# %% notebook cell 6
from io import BytesIO
from urllib.request import urlopen

def load_source(source):
    if str(source).startswith(('https://', 'http://')):
        with urlopen(source, timeout=45) as response:
            payload = response.read()
    else:
        payload = Path(source).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    frame = pd.read_csv(BytesIO(payload), dtype={'Station_Code': str, 'BOD': str}, keep_default_na=False)
    return frame, digest

# CHANGE C17: Pin the exact source bytes on first run. On resume use the same snapshot.
# A changed GitHub file must not silently alter an ongoing experiment.
source_snapshot = OUT_DIR/'source_dataset.csv'
if source_snapshot.exists():
    if str(DATA_SOURCE) != DATA_URL and Path(DATA_SOURCE).exists():
        if hashlib.sha256(Path(DATA_SOURCE).read_bytes()).hexdigest() != hashlib.sha256(source_snapshot.read_bytes()).hexdigest():
            raise RuntimeError('Explicit data source differs from pinned snapshot; use a new project.')
    raw, dataset_sha256 = load_source(source_snapshot)
else:
    if str(DATA_SOURCE).startswith(('https://','http://')):
        with urlopen(DATA_SOURCE,timeout=45) as response: payload=response.read()
    else: payload=Path(DATA_SOURCE).read_bytes()
    import uuid
    tmp=source_snapshot.with_name('source_dataset.'+uuid.uuid4().hex+'.tmp')
    tmp.write_bytes(payload); os.replace(tmp,source_snapshot)
    raw, dataset_sha256 = load_source(source_snapshot)
required = ['Station_Code', 'Station_Name', 'State', 'Year', 'Extrema_Type'] + ALL_PARAMS
assert set(raw.columns) == set(required), f'Unexpected columns: {list(raw.columns)}'
raw = raw[required].copy()
years = pd.to_numeric(raw['Year'], errors='raise')
assert np.isfinite(years).all() and (years == years.astype(int)).all(), 'Non-integer year'
raw['Year'] = years.astype(int)
assert len(raw) == 256, f'Expected corrected dataset: 256 rows, got {len(raw)}'
assert not raw[required].astype(str).apply(lambda c: c.str.strip().eq('')).any().any(), 'Blank value found'
assert not raw.duplicated(['Station_Code', 'Year', 'Extrema_Type']).any(), 'Duplicate record identifier'
assert set(raw['Year']) == set(range(2013, 2021))
assert set(raw['State']) == set(ALL_REGIONS)
assert set(raw['Extrema_Type']) == {'MIN_MAX', 'MAX_MIN'}
expected_codes = {
    'Uttar Pradesh': {'1062','1146','1067','1070','1046'},
    'Bihar': {'1074','2552','1818','3118','3117'},
    'West Bengal': {'1080','1054','1053','1470','1052','1472'},
}
for region, codes in expected_codes.items():
    assert set(raw.loc[raw.State == region, 'Station_Code']) == codes, region
assert raw.groupby('Station_Code').State.nunique().eq(1).all()
assert raw.groupby(['Station_Code','Year']).size().eq(2).all()
assert raw.groupby('Station_Code').size().eq(16).all()
assert raw.groupby(['Station_Code','Year']).Extrema_Type.nunique().eq(2).all()
bdl_mask = raw['BOD'].str.strip().str.upper().eq('BDL')
assert bdl_mask.sum() == 1, 'Expected exactly one BDL entry in master source'
bdl_row = raw.loc[bdl_mask].iloc[0]
assert (bdl_row.Station_Code, bdl_row.Year, bdl_row.Extrema_Type) == ('1062',2020,'MIN_MAX')
# Numeric working copy: NaN is only an internal marker for censored BOD; raw remains untouched.
numeric = raw.copy()
for col in ALL_PARAMS:
    values = raw[col].mask(bdl_mask) if col == 'BOD' else raw[col]
    numeric[col] = pd.to_numeric(values, errors='raise')
    assert np.isfinite(numeric.loc[~bdl_mask if col == 'BOD' else np.ones(len(raw),dtype=bool), col]).all(), col
assert numeric[ALL_PARAMS].isna().sum().to_dict() == {c: int(c == 'BOD') for c in ALL_PARAMS}
assert (numeric[['EC','BOD','TC','DO']].dropna() >= 0).all().all()
# Pair ordering check; the censored BOD cannot be compared numerically before substitution.
lo = numeric[numeric.Extrema_Type == 'MIN_MAX'].set_index(['Station_Code','Year']).sort_index()
hi = numeric[numeric.Extrema_Type == 'MAX_MIN'].set_index(['Station_Code','Year']).sort_index()
assert lo.index.equals(hi.index)
for col in FEATURES + ['TC']:
    assert not (lo[col] > hi[col]).any(), f'Invalid predictor extrema ordering: {col}'
assert not (lo.DO < hi.DO).any(), 'Invalid DO extrema ordering'
print('Source:', DATA_SOURCE, '\nSHA-256:', dataset_sha256)
display(raw.loc[bdl_mask])
display(raw.groupby(['State','Year']).size().unstack())

# %% notebook cell 8
@dataclass
class Split:
    X: np.ndarray
    y: np.ndarray
    y_scaled: np.ndarray
    ids: pd.DataFrame
    def neural_X(self, name):
        # 🔴 CHANGE C25: X holds [previous-year features, current-year features].
        # Reshape only within a preconstructed window, never across arbitrary rows.
        # The optional CNN retains feature-axis convolution over the eight values.
        assert self.X.shape[1] == SEQUENCE_LENGTH * len(FEATURES)
        return self.X[..., None] if name == '1D-CNN' else self.X.reshape(-1, SEQUENCE_LENGTH, len(FEATURES))

@dataclass
class RegionData:
    train: Split
    val: Split
    test: Split
    x_scaler: MinMaxScaler
    y_scaler: MinMaxScaler
    audit: list
    rules: list
    processed_rows: pd.DataFrame  # all source rows, including context-only 2013
    windows: pd.DataFrame  # target and historical record identity audit

ID_COLS = ['Station_Code','Station_Name','State','Year','Extrema_Type']

def prepare_region(frame, region, policy=OUTLIER_POLICY):
    regional = frame.loc[frame.State == region].copy()
    groups = {'train': regional[regional.Year.isin(TRAIN_YEARS)].copy(),
              'val': regional[regional.Year == VAL_YEAR].copy(),
              'test': regional[regional.Year == TEST_YEAR].copy()}
    assert sum(map(len, groups.values())) == len(regional)
    assert [len(groups[k]) for k in groups] == ([72,12,12] if region == 'West Bengal' else [60,10,10])
    original = {k:g[FEATURES].copy() for k,g in groups.items()}
    arrays = {k:g.copy() for k,g in original.items()}
    masks = {k:g.BOD.isna() for k,g in arrays.items()}
    audit, rules = [], []
    for k, g in arrays.items():
        for idx in g.index[masks[k]]:
            audit.append({**groups[k].loc[idx, ID_COLS].to_dict(), 'Split': k, 'Parameter':'BOD',
                          'Original':'BDL','Replacement':BDL_VALUE,'Reason':'BDL lower-bound approximation'})
        g.loc[masks[k], 'BOD'] = BDL_VALUE
        assert np.isfinite(g.to_numpy(float)).all()
    train_reference = arrays['train'].copy()  # independent reference; never mutate while fitting rules
    for col in FEATURES:
        q1,q3 = train_reference[col].quantile([.25,.75])
        iqr = q3-q1
        lower,upper = q1-1.5*iqr,q3+1.5*iqr
        inlier = train_reference[col].between(lower,upper)
        replacement = float(train_reference.loc[inlier,col].mean())
        assert np.isfinite(replacement)
        rules.append(dict(State=region, Parameter=col, Q1=q1,Q3=q3,Lower=lower,Upper=upper,
                          InlierMean=replacement, Policy=policy))
        if policy == 'iqr_mean':
            for k,g in arrays.items():
                flagged = ~g[col].between(lower,upper)
                if col == 'BOD':
                    flagged &= ~masks[k]  # retain explicit censoring rule, even if outside training IQR
                for idx in g.index[flagged]:
                    audit.append({**groups[k].loc[idx, ID_COLS].to_dict(), 'Split':k,'Parameter':col,
                                  'Original':float(g.loc[idx,col]),'Replacement':replacement,
                                  'Reason':'Outside training-fitted IQR bounds'})
                g.loc[flagged,col] = replacement
    xsc = MinMaxScaler(clip=False).fit(arrays['train'])
    # 🔴 CHANGE C25: Fit the target scaler only on actual training targets (2014–2018).
    # 2013 predictors are still legitimate training context; 2013 DO is not a target.
    train_targets = groups['train'].loc[groups['train'].Year.isin(TRAIN_TARGET_YEARS)]
    ysc = MinMaxScaler(clip=False).fit(train_targets[['DO']].to_numpy(float))

    # Transform source rows once using training-fitted rules. Keep a separate row-level
    # export for boxplots and preprocessing audit: windows overlap, source rows do not.
    processed = []
    for k,g in groups.items():
        p = pd.concat([g[ID_COLS].reset_index(drop=True),
                       arrays[k].reset_index(drop=True)], axis=1)
        p['Split'] = 'validation' if k == 'val' else k
        p['DO'] = g.DO.to_numpy(float)
        processed.append(p)
    processed_rows = pd.concat(processed, ignore_index=True)
    scaled = xsc.transform(processed_rows[FEATURES])
    assert np.isfinite(scaled).all()
    keycols = ['Station_Code','Year','Extrema_Type']
    lookup = {tuple(k): i for i,k in enumerate(processed_rows[keycols].itertuples(index=False,name=None))}
    assert len(lookup) == len(processed_rows)
    output, window_rows = {}, []
    for k,g in groups.items():
        if k == 'train':
            g = g.loc[g.Year.isin(TRAIN_TARGET_YEARS)]
        # Preserve source target order for checkpoint/report alignment. Lookup by exact
        # identity, not CSV row adjacency; reject missing years rather than bridging gaps.
        vectors = []
        for row in g.itertuples(index=False):
            years = list(range(row.Year-SEQUENCE_LENGTH+1,row.Year+1))
            keys = [(row.Station_Code,year,row.Extrema_Type) for year in years]
            if not all(key in lookup for key in keys):
                raise ValueError(f'Missing consecutive history: {keys}')
            idx = [lookup[key] for key in keys]
            context = processed_rows.iloc[idx]
            assert context.Year.tolist() == years
            assert context.State.eq(region).all() and context.Station_Code.eq(row.Station_Code).all()
            assert context.Extrema_Type.eq(row.Extrema_Type).all()
            assert max(years) == row.Year  # never a future-year predictor
            vectors.append(scaled[idx].reshape(-1))
            window_rows.append({**{c:getattr(row,c) for c in ID_COLS},
                'Split':'validation' if k=='val' else k,
                'Input_Start_Year':years[0], 'Input_End_Year':years[-1],
                'Sequence_Length':SEQUENCE_LENGTH})
        X = np.stack(vectors)
        y = g.DO.to_numpy(float)
        ys = ysc.transform(y[:,None]).ravel()
        assert X.shape == (len(g), SEQUENCE_LENGTH*len(FEATURES)) and np.isfinite(X).all()
        assert np.isfinite(ys).all()
        output[k] = Split(X,y,ys,g[ID_COLS].reset_index(drop=True))
    expected = [60,12,12] if region=='West Bengal' else [50,10,10]
    assert [len(output[k].y) for k in ('train','val','test')] == expected
    return RegionData(output['train'],output['val'],output['test'],xsc,ysc,audit,rules,
                      processed_rows,pd.DataFrame(window_rows))



# %% notebook cell 9
@keras.saving.register_keras_serializable(package='Ganges')
class TemporalAttention(layers.Layer):
    # Original additive temporal attention equation, with broadcast-safe Keras 3 ops.
    def build(self, input_shape):
        d = int(input_shape[-1])
        self.W = self.add_weight(name='attention_weight',shape=(d,d),initializer='random_normal')
        self.b = self.add_weight(name='attention_bias',shape=(d,),initializer='zeros')
        self.u = self.add_weight(name='attention_context_vector',shape=(d,),initializer='random_normal')
        super().build(input_shape)
    def call(self, x):
        u = ops.tanh(ops.matmul(x,self.W)+self.b)
        scores = ops.sum(u*self.u,axis=-1)
        weights = ops.softmax(scores,axis=1)
        return ops.sum(x*ops.expand_dims(weights,-1),axis=1)


def build_neural(name, cfg, d):
    h = cfg.get('h', 0)
    assert d == SEQUENCE_LENGTH * len(FEATURES)  # C25: flattened input width
    if name == '1D-CNN':
        # 🔴 C25: Optional feature-axis CNN now sees eight flattened lag/current values; kernel size one unchanged.
        model = keras.Sequential([keras.Input((d,1)),layers.Conv1D(cfg['filters'],1,activation='relu'),
                                  layers.Flatten(),layers.Dense(100,activation='relu'),layers.Dense(1)])
        model.compile(optimizer=keras.optimizers.Adam(),loss='mse')
        return model
    blocks = {
        'RNN': lambda: [layers.SimpleRNN(h),layers.Dropout(DROPOUT)],
        'GRU': lambda: [layers.GRU(h,reset_after=True),layers.Dropout(DROPOUT)],
        'GRU-LSTM': lambda: [layers.GRU(h,return_sequences=True,reset_after=True),layers.LSTM(100),layers.Dropout(DROPOUT)],
        'Bi-GRU': lambda: [layers.Bidirectional(layers.GRU(h,reset_after=True),merge_mode='concat'),layers.Dropout(DROPOUT)],
        'LSTM': lambda: [layers.LSTM(h),layers.Dropout(DROPOUT)],
        'AT-LSTM': lambda: [layers.LSTM(h,return_sequences=True),TemporalAttention(),layers.Dropout(DROPOUT)],
        'DRNN': lambda: [layers.SimpleRNN(h,return_sequences=True),layers.Dropout(DROPOUT),
                         layers.SimpleRNN(50,return_sequences=True),layers.Dropout(DROPOUT),layers.SimpleRNN(50),layers.Dropout(DROPOUT)],
        'LSTM-RNN': lambda: [layers.LSTM(h,return_sequences=True),layers.Dropout(DROPOUT),layers.SimpleRNN(50),layers.Dropout(DROPOUT)],
        'Bi-GRU-LSTM': lambda: [layers.Bidirectional(layers.GRU(h,return_sequences=True,reset_after=True)),
                                layers.Bidirectional(layers.LSTM(50)),layers.Dropout(DROPOUT)],
    }
    model = keras.Sequential([keras.Input((SEQUENCE_LENGTH,len(FEATURES))),*blocks[name](),layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),loss='mse')
    return model

class RBFRegressor:
    def __init__(self, alpha):
        self.alpha = alpha
    def fit(self,X,y):
        n = min(100,len(np.unique(X,axis=0)))
        self.centers = KMeans(n_clusters=n,random_state=42,n_init=10).fit(X).cluster_centers_
        distances = euclidean_distances(self.centers,self.centers[:1]).ravel()
        width = np.median(distances)/np.sqrt(2*np.log(2))
        # Guard degenerate center configurations without using held-out data.
        self.sigma = float(width if width>1e-12 else 1.0)
        self.gamma = 1/(2*self.sigma**2)
        self.reg = Ridge(alpha=self.alpha,fit_intercept=False).fit(rbf_kernel(X,self.centers,gamma=self.gamma),y)
        return self
    def predict(self,X):
        return self.reg.predict(rbf_kernel(X,self.centers,gamma=self.gamma))

class GRNNRegressor:
    def __init__(self,sigma):
        if sigma<=0: raise ValueError('sigma must be positive')
        self.sigma=sigma
    def fit(self,X,y):
        self.X=np.array(X,copy=True)
        self.y=np.array(y,copy=True).ravel()
        return self
    def predict(self,X):
        dist2=euclidean_distances(X,self.X,squared=True)
        # Stable normalized Gaussian weights; avoids underflow for small sigma.
        weights=softmax(-dist2/(2*self.sigma**2),axis=1)
        return weights@self.y

UNSCALED_TARGET = {'MLR','PR','MLP'}  # preserved from original code

def build_classical(name,cfg,seed):
    if name=='MLR': return LinearRegression()
    if name=='PR': return make_pipeline(PolynomialFeatures(degree=cfg['degree']),Ridge(alpha=cfg['alpha']))
    if name=='SVR': return SVR(kernel='rbf',C=cfg['C'],epsilon=cfg['epsilon'])
    if name=='MLP': return MLPRegressor(hidden_layer_sizes=(cfg['h'],),solver='adam',learning_rate_init=.1,
                                       max_iter=MLP_MAX_ITER,random_state=seed)
    if name=='RBFN': return RBFRegressor(cfg['alpha'])
    if name=='GRNN': return GRNNRegressor(cfg['sigma'])
    raise ValueError(name)

# %% notebook cell 10
def grid_for(name):
    if name=='MLR': return [{}]
    if name=='PR': return [dict(degree=d,alpha=a) for d,a in product([1] if SMOKE else range(1,8),[1] if SMOKE else [1,.1,.01])]
    if name=='SVR': return [dict(C=c,epsilon=e) for c,e in product([1] if SMOKE else [1,.1,.01],[.1] if SMOKE else [.1,.01,.001])]
    if name=='MLP': return [dict(h=h) for h in ([4] if SMOKE else range(20,201,20))]
    if name=='RBFN': return [dict(alpha=a) for a in ([1] if SMOKE else [1,.1,.01,.001])]
    if name=='GRNN': return [dict(sigma=s) for s in ([.5] if SMOKE else [.1,.5,1,2])]
    if name=='1D-CNN': return [dict(filters=f,batch=32) for f in ([8] if SMOKE else [8,16,32,64,128])]
    if name in NEURAL: return [dict(h=h,batch=b) for b,h in product(BATCH_SIZES,H_VALUES)]
    raise ValueError(name)

def search_repeats(name):
    # Original MLP/CNN grid used one fit per configuration; recurrent models used ten.
    return SEARCH_REPEATS if name in NEURAL and name!='1D-CNN' else 1

def final_repeats(name):
    return FINAL_REPEATS if name in NEURAL or name == ENSEMBLE else MLP_REPEATS if name=='MLP' else 1

def inverse_y(d,pred):
    return d.y_scaler.inverse_transform(np.asarray(pred).reshape(-1,1)).ravel()

def metrics(y,p):
    y,p=np.asarray(y,dtype=float).ravel(),np.asarray(p,dtype=float).ravel()
    if y.shape!=p.shape or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError('Non-finite or misaligned predictions')
    if len(y)<2 or np.ptp(y)==0: raise ValueError('R2 requires nonconstant targets')
    mse=mean_squared_error(y,p)
    denom=np.sum((np.abs(p-y.mean())+np.abs(y-y.mean()))**2)
    ia=1-np.sum((y-p)**2)/denom if denom>0 else np.nan
    pbias=100*np.sum(y-p)/np.sum(y) if np.sum(y)!=0 else np.nan
    return dict(MSE=float(mse),RMSE=float(np.sqrt(mse)),R2=float(r2_score(y,p)),IA=float(ia),PBIAS=float(pbias))

# CHANGE C11: the tuning interface receives ONLY train and validation data, not the test split.
# Test predictions are impossible through tune_model itself; they are generated after freezing choices.
@dataclass
class FitData:
    train: Split
    val: Split
    y_scaler: MinMaxScaler

def fit_one(name,cfg,d,seed):
    if name in NEURAL:
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model=build_neural(name,cfg,d.train.X.shape[1])
        is_cnn=name=='1D-CNN'
        callbacks=[] if is_cnn else [keras.callbacks.EarlyStopping(monitor='val_loss',patience=PATIENCE,restore_best_weights=True)]
        hist=model.fit(d.train.neural_X(name),d.train.y_scaled,
                       validation_data=(d.val.neural_X(name),d.val.y_scaled),
                       epochs=CNN_EPOCHS if is_cnn else MAX_EPOCHS,batch_size=cfg['batch'],
                       callbacks=callbacks,verbose=0)
        if not all(np.isfinite(v).all() for v in hist.history.values()):
            raise FloatingPointError(f'Nonfinite training history for {name}, {cfg}, seed={seed}')
        return model, {k:[float(x) for x in v] for k,v in hist.history.items()}, int(model.count_params())
    model=build_classical(name,cfg,seed)
    target=d.train.y if name in UNSCALED_TARGET else d.train.y_scaled
    model.fit(d.train.X,target)
    return model,{},None

def predict_one(name,model,d,split):
    if name in NEURAL:
        # Direct forward call avoids Keras predict progress and extra tracing overhead.
        p=ops.convert_to_numpy(model(split.neural_X(name),training=False)).ravel()
    else:
        p=np.asarray(model.predict(split.X)).ravel()
    p=p if name in UNSCALED_TARGET else inverse_y(d,p)
    if p.shape!=split.y.shape or not np.isfinite(p).all(): raise ValueError(f'Bad predictions: {name}')
    return p

# Small self-tests of exact metric semantics, GRNN and two-position attention.
assert metrics([1,2,3],[1,2,3])==dict(MSE=0.,RMSE=0.,R2=1.,IA=1.,PBIAS=0.)
assert np.isclose(metrics([2,4],[1,3])['PBIAS'],100/3)
assert np.isclose(GRNNRegressor(1).fit([[0],[2]],[1,3]).predict([[1]])[0],2)
# 🔴 CHANGE C25: Verify two-position attention against a known uniform-weight case.
a=TemporalAttention(); inp=np.array([[[1.,2.,3.],[3.,4.,5.]],[[4.,5.,6.],[8.,9.,10.]]],dtype=np.float32)
_ = a(inp)
a.u.assign(ops.zeros_like(a.u))
np.testing.assert_allclose(ops.convert_to_numpy(a(inp)),inp.mean(axis=1),atol=1e-6)
print('Metric, Gaussian regression and attention checks passed.')

# %% notebook cell 11
def mean_ensemble(member_predictions):
    # CHANGE C15: exactly four aligned finite vectors; no silent missing-member averaging.
    if set(member_predictions) != set(PROPOSED):
        raise ValueError('Exactly the four predefined ensemble members are required')
    vectors = [np.asarray(member_predictions[m], dtype=float) for m in PROPOSED]
    if any(v.ndim != 1 or v.shape != vectors[0].shape or not np.isfinite(v).all() for v in vectors):
        raise ValueError('Missing, nonfinite or misaligned ensemble predictions')
    if not vectors[0].size:
        raise ValueError('Empty ensemble predictions')
    return np.mean(np.stack(vectors, axis=0), axis=0)

np.testing.assert_allclose(mean_ensemble(dict(zip(PROPOSED, [[6,8],[7,9],[8,10],[7,9]]))), [7,9])
try:
    mean_ensemble({PROPOSED[0]: [1.]})
except ValueError:
    pass
else:
    raise AssertionError('Missing constituent must be rejected')



# %% notebook cell 13
# CHANGE C17: One atomic checkpoint per completed fit; interrupted fits alone are repeated.
# Search checkpoints never contain test predictions. All selected-scope model-region searches must
# finish before the immutable selection manifest permits any test evaluation.
import sys, tempfile, uuid

def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def digest_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

# No selection or stage filter is included in the protocol fingerprint: they only schedule
# work, not change the experiment. Any changed scientific settings require a new directory.
# 🔴 CHANGE C25: Separate protocol and directory prevent reusing L=1 checkpoints.
protocol = dict(schema=2, sequence_length=SEQUENCE_LENGTH,
    train_target_years=TRAIN_TARGET_YEARS, window_order='oldest_to_current',
    window_group=['Station_Code','Extrema_Type'], code_revision=CODE_REVISION, mode=RUN_MODE, dataset_sha256=dataset_sha256,
    regions=REGIONS, models=MODEL_NAMES, candidates=CANDIDATES, ensemble=ENSEMBLE_CONFIG,
    features=FEATURES, train_years=TRAIN_YEARS, validation_year=VAL_YEAR, test_year=TEST_YEAR,
    outlier_policy=OUTLIER_POLICY, bdl_value=BDL_VALUE, base_seed=BASE_SEED,
    dropout=DROPOUT, learning_rate=LEARNING_RATE, patience=PATIENCE,
    max_epochs=MAX_EPOCHS, cnn_epochs=CNN_EPOCHS, mlp_max_iter=MLP_MAX_ITER,
    grids={m:grid_for(m) for m in MODEL_NAMES},
    search_repeats={m:search_repeats(m) for m in MODEL_NAMES},
    final_repeats={m:final_repeats(m) for m in EVALUATED_MODELS},
    versions=dict(python=platform.python_version(), keras=keras.__version__, backend=keras.backend.backend(),
                  backend_version=version({'tensorflow':'tensorflow','torch':'torch','jax':'jax'}[keras.backend.backend()]),
                  numpy=np.__version__, pandas=pd.__version__, sklearn=version('scikit-learn'), scipy=version('scipy')))
protocol_id = digest_json(protocol)
protocol_path = OUT_DIR/'protocol.json'
if protocol_path.exists():
    if read_json(protocol_path) != {'protocol_id':protocol_id,'protocol':protocol}:
        raise RuntimeError('Checkpoint protocol changed (dataset, settings, code or software versions). Use a NEW project directory; do not mix results.')
else:
    if (OUT_DIR/'search').exists() or (OUT_DIR/'final').exists():
        raise RuntimeError('Existing checkpoints without protocol.json; use a new directory.')
    atomic_json(protocol_path, {'protocol_id':protocol_id,'protocol':protocol})
print('Protocol:',protocol_id)
print('Total expected search fits:',sum(len(grid_for(m))*search_repeats(m) for m in MODEL_NAMES)*len(REGIONS))
print('Total expected final fits:',sum(final_repeats(m) for m in MODEL_NAMES)*len(REGIONS))



# %% notebook cell 15
stat_rows = []
for region, group in numeric[numeric.State.isin(REGIONS)].groupby('State', sort=False):
    for col in ALL_PARAMS:
        x = group[col].dropna()
        sd = x.std(ddof=1)
        stat_rows.append(dict(State=region, Parameter=col, n=len(x), Max=x.max(), Min=x.min(),
                              Mean=x.mean(), Median=x.median(), SD=sd,
                              CV=np.nan if col in ['Temperature','pH'] or x.mean()==0 else sd/x.mean(),
                              Skewness=x.skew()))
statistics = pd.DataFrame(stat_rows)
statistics.to_csv(OUT_DIR/'descriptive_statistics.csv', index=False)
display(statistics.round(3))
training_raw = numeric[numeric.Year.isin(TRAIN_YEARS)]
correlation_tables = []
for name, group in [('Pooled', training_raw)] + list(training_raw[training_raw.State.isin(REGIONS)].groupby('State', sort=False)):
    corr = group[ALL_PARAMS].corr(method='pearson')
    correlation_tables.append(corr.assign(Region=name).reset_index(names='Parameter'))
    print('Training-only Pearson correlations:', name)
    display(corr.round(3))
pd.concat(correlation_tables, ignore_index=True).to_csv(OUT_DIR/'training_correlations.csv', index=False)

# %% notebook cell 16
prepared = {r:prepare_region(numeric,r) for r in REGIONS}
audit_table = pd.DataFrame([a for d in prepared.values() for a in d.audit], columns=ID_COLS+['Split','Parameter','Original','Replacement','Reason'])
rules_table = pd.DataFrame([a for d in prepared.values() for a in d.rules])
audit_table.to_csv(OUT_DIR/'preprocessing_changes.csv',index=False)
rules_table.to_csv(OUT_DIR/'training_preprocessing_rules.csv',index=False)
# CHANGE C08: audit the absence of preprocessing leakage by perturbing held-out data.
# The fitted train representation, bounds and scaler parameters must remain identical.
for r,d in prepared.items():
    probe = numeric.copy()
    mask = (probe.State==r) & (probe.Year>=VAL_YEAR)
    probe.loc[mask, ALL_PARAMS] = probe.loc[mask, ALL_PARAMS] + 1000
    check = prepare_region(probe,r)
    np.testing.assert_array_equal(d.train.X,check.train.X)
    np.testing.assert_array_equal(d.train.y_scaled,check.train.y_scaled)
    np.testing.assert_array_equal(d.x_scaler.data_min_,check.x_scaler.data_min_)
    np.testing.assert_array_equal(d.x_scaler.data_max_,check.x_scaler.data_max_)
    np.testing.assert_array_equal(d.y_scaler.data_min_,check.y_scaler.data_min_)
    np.testing.assert_array_equal(d.y_scaler.data_max_,check.y_scaler.data_max_)
    assert d.rules == check.rules
    # C25: verify every model window against independently indexed transformed source rows.
    source = d.processed_rows.set_index(['Station_Code','Year','Extrema_Type'])
    for split in (d.train,d.val,d.test):
        assert split.neural_X('GRU').shape == (len(split.y),2,4)
        for i,row in enumerate(split.ids.itertuples(index=False)):
            v = source.loc[[(row.Station_Code,row.Year-1,row.Extrema_Type),
                            (row.Station_Code,row.Year,row.Extrema_Type)],FEATURES]
            np.testing.assert_allclose(split.X[i],d.x_scaler.transform(v).reshape(-1))
    print(r, 'train/val/test recurrent shapes:',*[s.neural_X('GRU').shape for s in (d.train,d.val,d.test)],'| leakage and window checks passed')
display(audit_table)
# CHANGE C20: Save aligned training values in original units for report-only boxplots.
# C25: preserve all 256 row-level inputs for raw/preprocessed comparison, separately
# from the 224 model windows (160 training + 32 validation + 32 test).
processed = pd.concat([d.processed_rows for d in prepared.values()],ignore_index=True)
windows = pd.concat([d.windows for d in prepared.values()],ignore_index=True)
# C26: Validate the selected scope counts.
expected_raw = sum(96 if r=='West Bengal' else 80 for r in REGIONS)
expected_train = sum(60 if r=='West Bengal' else 50 for r in REGIONS)
expected_holdout = sum(12 if r=='West Bengal' else 10 for r in REGIONS)
assert len(processed)==expected_raw and len(windows)==expected_train+2*expected_holdout
assert windows.groupby('Split').size().to_dict()=={'train':expected_train,'validation':expected_holdout,'test':expected_holdout}
processed.to_csv(OUT_DIR/'processed_inputs.csv',index=False)
windows.to_csv(OUT_DIR/'sequence_windows.csv',index=False)


# %% notebook cell 18
def case_path(stage, region, model, suffix):
    return OUT_DIR/stage/region.replace(' ','_')/model/(suffix+'.json')

def search_path(r,m,i,j):
    return case_path('search',r,m,f'g{i:03d}_r{j+1:03d}')

def final_path(r,m,j):
    return case_path('final',r,m,f'r{j+1:03d}')

def expected_search(r,m,i,j):
    return dict(protocol_id=protocol_id,stage='search',state=r,model=m,grid_index=i,
                config=grid_for(m)[i],run=j+1,seed=BASE_SEED+j)

def ids_for(split):
    # String station codes + integer years + extrema type uniquely identify each row.
    return split.ids[ID_COLS].to_dict('records')

def load_search(r,m,i,j):
    path=search_path(r,m,i,j)
    if not path.exists(): return None
    obj=read_json(path); expected=expected_search(r,m,i,j)
    if any(obj.get(k)!=v for k,v in expected.items()): raise ValueError(f'Invalid search checkpoint {path}')
    d=prepared[r]; p=np.asarray(obj['predictions'],float)
    if obj['ids']!=ids_for(d.val) or obj['observed']!=d.val.y.tolist(): raise ValueError(f'Validation record mismatch {path}')
    if p.shape!=d.val.y.shape or not np.isfinite(p).all(): raise ValueError(f'Invalid predictions {path}')
    if not np.isclose(obj['r2'],metrics(d.val.y,p)['R2'],rtol=1e-10,atol=1e-12): raise ValueError(f'Score mismatch {path}')
    return obj

# C37: deterministic, disjoint fit ownership. All original seeds and calculations retained.
def owns_fit(m, i, j, repeats):
    # CPU models remain on worker 0. Neural jobs are striped by their original grid/run indices.
    return args.shards == 1 or (args.shard == 0 if m not in NEURAL else (MODEL_NAMES.index(m)+i*repeats+j)%args.shards == args.shard)

def run_search_case(r,m):
    d=prepared[r]; trainval=FitData(d.train,d.val,d.y_scaler)
    for i,cfg in enumerate(grid_for(m)):
        for j in range(search_repeats(m)):
            if not owns_fit(m,i,j,search_repeats(m)): continue
            if load_search(r,m,i,j) is not None: continue
            model,_,_=fit_one(m,cfg,trainval,BASE_SEED+j)
            p=predict_one(m,model,trainval,d.val)
            atomic_json(search_path(r,m,i,j), {**expected_search(r,m,i,j), 'ids':ids_for(d.val),
                'observed':d.val.y.tolist(),'predictions':p.tolist(),'r2':metrics(d.val.y,p)['R2']})
            del model
        print(f'Search {r} | {m} | grid {i+1}/{len(grid_for(m))} | shard {args.shard+1}/{args.shards} complete',flush=True)

def summarize_search():
    # CHANGE C18: regenerate aggregate logs from checkpoints, not mutable in-memory lists.
    choices={}; rows=[]; ensemble_rows=[]; missing=[]
    for r in REGIONS:
        choices[r]={}; members={}
        for m in MODEL_NAMES:
            scores_by_grid=[]
            for i,cfg in enumerate(grid_for(m)):
                obs=[load_search(r,m,i,j) for j in range(search_repeats(m))]
                if any(o is None for o in obs):
                    missing.append((r,m,i+1,sum(o is None for o in obs))); continue
                scores=[o['r2'] for o in obs]; avg=float(np.mean(scores))
                row=dict(State=r,Model=m,GridIndex=i,Config=json.dumps(cfg,sort_keys=True),MeanValR2=avg,
                         SDValR2=float(np.std(scores,ddof=1)) if len(scores)>1 else np.nan,
                         SearchRuns=len(scores),ValR2ByRun=json.dumps(scores))
                rows.append(row); scores_by_grid.append((i,avg,obs))
            if len(scores_by_grid)!=len(grid_for(m)): continue
            # Exact full-precision validation score; first grid entry resolves exact ties.
            i,avg,obs=max(scores_by_grid,key=lambda x:x[1])
            choices[r][m]=dict(config=grid_for(m)[i],grid_index=i,tuning_r2=avg)
            if m in PROPOSED: members[m]=obs
        if set(members)==set(PROPOSED):
            scores=[]
            for j in range(SEARCH_REPEATS):
                vectors={m:np.asarray(members[m][j]['predictions'],float) for m in PROPOSED}
                p=mean_ensemble(vectors); y=prepared[r].val.y
                assert np.mean((y-p)**2)<=np.mean([np.mean((y-v)**2) for v in vectors.values()])+1e-10
                scores.append(metrics(y,p)['R2'])
                rec=prepared[r].val.ids.assign(Run=j+1,Seed=BASE_SEED+j,Observed_DO=y,Predicted_DO=p)
                for m in PROPOSED: rec[f'Pred_{m}']=vectors[m]
                ensemble_rows.extend(rec.to_dict('records'))
            avg=float(np.mean(scores)); choices[r][ENSEMBLE]=dict(config=ENSEMBLE_CONFIG,grid_index=0,tuning_r2=avg)
            rows.append(dict(State=r,Model=ENSEMBLE,GridIndex=0,Config=json.dumps(ENSEMBLE_CONFIG,sort_keys=True),
                        MeanValR2=avg,SDValR2=float(np.std(scores,ddof=1)) if len(scores)>1 else np.nan,
                        SearchRuns=len(scores),ValR2ByRun=json.dumps(scores)))
    pd.DataFrame(rows,columns=['State','Model','GridIndex','Config','MeanValR2','SDValR2','SearchRuns','ValR2ByRun']).to_csv(OUT_DIR/'validation_search.csv',index=False)
    pd.DataFrame(ensemble_rows,columns=ID_COLS+['Run','Seed','Observed_DO','Predicted_DO']+[f'Pred_{m}' for m in PROPOSED]).to_csv(OUT_DIR/'ensemble_selection_predictions.csv',index=False)
    pd.DataFrame(missing,columns=['State','Model','GridNumber','MissingRuns']).to_csv(OUT_DIR/'search_pending.csv',index=False)
    if missing:
        if (OUT_DIR/'frozen_selection.json').exists(): raise RuntimeError('Frozen selection exists but search checkpoints missing; restore them.')
        print('Search fits still pending:',sum(x[3] for x in missing)); return None
    selected={r:max(CANDIDATES,key=lambda m:choices[r][m]['tuning_r2']) for r in REGIONS}
    selection=dict(protocol_id=protocol_id,choices=choices,selected=selected)
    manifest={**selection,'selection_id':digest_json(selection)}
    path=OUT_DIR/'frozen_selection.json'
    if path.exists() and read_json(path)!=manifest: raise RuntimeError('Frozen selection differs; do not overwrite after seeing test results.')
    if not path.exists(): atomic_json(path,manifest)
    print('Frozen validation-selected candidates:',selected)
    return manifest

def load_final(r,m,j,manifest):
    path=final_path(r,m,j)
    if not path.exists(): return None
    obj=read_json(path)
    expect=dict(protocol_id=protocol_id,selection_id=manifest['selection_id'],stage='final',state=r,model=m,
                config=manifest['choices'][r][m]['config'],run=j+1,seed=BASE_SEED+1000+j)
    if any(obj.get(k)!=v for k,v in expect.items()): raise ValueError(f'Invalid final checkpoint {path}')
    d=prepared[r]
    for s,split in [('train',d.train),('validation',d.val),('test',d.test)]:
        p=obj['splits'][s]
        if p['ids']!=ids_for(split) or p['observed']!=split.y.tolist(): raise ValueError(f'Record mismatch {path}')
        metrics(split.y,p['predictions'])
    return obj

def run_final_case(r,m,manifest):
    if manifest is None: raise RuntimeError('Finish all selected-scope search cases and freeze selection before final evaluation.')
    d=prepared[r]; trainval=FitData(d.train,d.val,d.y_scaler); cfg=manifest['choices'][r][m]['config']
    for j in range(final_repeats(m)):
        if not owns_fit(m,0,j,final_repeats(m)): continue
        if load_final(r,m,j,manifest) is not None: continue
        seed=BASE_SEED+1000+j
        model,history,n_params=fit_one(m,cfg,trainval,seed)
        splits={}
        for s,split in [('train',d.train),('validation',d.val),('test',d.test)]:
            p=predict_one(m,model,trainval,split)
            splits[s]=dict(ids=ids_for(split),observed=split.y.tolist(),predictions=p.tolist())
        atomic_json(final_path(r,m,j),dict(protocol_id=protocol_id,selection_id=manifest['selection_id'],
            stage='final',state=r,model=m,config=cfg,run=j+1,seed=seed,params=n_params,history=history,splits=splits))
        del model
        print(f'Final {r} | {m} | run {j+1}/{final_repeats(m)} saved',flush=True)

# CHANGE C19: progress is derived from expected checkpoint filenames, with no fitted models
# kept in memory. Run sequentially in ONE runtime per project directory; no concurrent writers.
# C37: coordinator alone owns protocol/selection/report files. Worker preparation is isolated;
# only its assigned atomic fit checkpoint is written to the canonical shared project.
if args.phase == 'probe':
    if not SMOKE or not args.probe_output: raise ValueError('Probe requires SMOKE and output path')
    probe = {}
    for r in REGIONS:
        d=prepared[r]; trainval=FitData(d.train,d.val,d.y_scaler)
        for m in MODEL_NAMES:
            cfg=grid_for(m)[0]
            model,history,params=fit_one(m,cfg,trainval,BASE_SEED)
            probe[m]={'prediction':predict_one(m,model,trainval,d.val).tolist(),'history':history,'params':params}
            del model
    atomic_json(args.probe_output,probe)
    sys.exit(0)
if args.phase == 'init': sys.exit(0)
if args.phase in ('search','final'):
    OUT_DIR=Path(args.shared_dir).resolve()
    if read_json(OUT_DIR/'protocol.json') != {'protocol_id':protocol_id,'protocol':protocol}:
        raise RuntimeError('Worker protocol mismatch; refusing to mix checkpoints')
    if args.phase=='search':
        for r in WORK_REGIONS:
            for m in WORK_MODELS: run_search_case(r,m)
    else:
        frozen=read_json(OUT_DIR/'frozen_selection.json')
        if frozen['protocol_id']!=protocol_id or frozen['selection_id']!=digest_json({k:v for k,v in frozen.items() if k!='selection_id'}):
            raise RuntimeError('Frozen selection mismatch')
        for r in WORK_REGIONS:
            for m in WORK_MODELS: run_final_case(r,m,frozen)
    sys.exit(0)
if args.phase=='select':
    if summarize_search() is None: raise RuntimeError('Search barrier incomplete')
    sys.exit(0)
if args.phase=='report':
    STAGE='STATUS' # report only, never fit; checks all checkpoints below
if STAGE in ('SEARCH','BOTH'):
    for r in WORK_REGIONS:
        for m in WORK_MODELS: run_search_case(r,m)
manifest=summarize_search()
if STAGE in ('FINAL','BOTH'):
    if manifest is None:
        print('Final evaluation not started: finish all selected-scope validation searches first.')
        if STAGE=='FINAL': raise RuntimeError('Incomplete validation search.')
    else:
        for r in WORK_REGIONS:
            for m in WORK_MODELS: run_final_case(r,m,manifest)
progress=[]
for r in REGIONS:
    for m in MODEL_NAMES:
        sn=len(grid_for(m))*search_repeats(m); fn=final_repeats(m)
        sc=sum(search_path(r,m,i,j).exists() for i in range(len(grid_for(m))) for j in range(search_repeats(m)))
        fc=sum(final_path(r,m,j).exists() for j in range(fn))
        progress.append(dict(State=r,Model=m,SearchCompleted=sc,SearchExpected=sn,FinalCompleted=fc,FinalExpected=fn))
progress=pd.DataFrame(progress); progress.to_csv(OUT_DIR/'progress.csv',index=False)
display(progress)
print('Checkpoint directory:',OUT_DIR.resolve())
print('Completed search / final:',progress.SearchCompleted.sum(), '/',progress.SearchExpected.sum(),';',progress.FinalCompleted.sum(),'/',progress.FinalExpected.sum())

assert manifest is not None and (progress.SearchCompleted==progress.SearchExpected).all() and (progress.FinalCompleted==progress.FinalExpected).all(), 'Selected scope incomplete; rerun to resume.'


# %% notebook cell 20
from pathlib import Path
from itertools import product
import hashlib, json, math, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from IPython.display import display

# C26: Reuse project and mode, without remounting or resetting.
ALLOW_SMOKE_REPORT = SMOKE
EXPORT_EXCEL = True
PROJECT = OUT_DIR

def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def digest_json(o): return hashlib.sha256(json.dumps(o,sort_keys=True,allow_nan=False).encode()).hexdigest()
meta=read_json(PROJECT/'protocol.json'); protocol=meta['protocol']; pid=meta['protocol_id']
if digest_json(protocol)!=pid: raise ValueError('Protocol fingerprint mismatch')
assert protocol['mode']==RUN_MODE and protocol['outlier_policy']==OUTLIER_POLICY
# 🔴 CHANGE C25: A report must not accidentally combine L=1 and L=2 runs.
assert protocol['schema']==2 and protocol['sequence_length']==2
assert protocol['window_order']=='oldest_to_current' and protocol['window_group']==['Station_Code','Extrema_Type']
assert protocol['train_target_years']==protocol['train_years'][1:]
if RUN_MODE!='FULL' and not ALLOW_SMOKE_REPORT: raise RuntimeError('SMOKE is not a scientific experiment. Set ALLOW_SMOKE_REPORT=True only for testing.')
if not (PROJECT/'frozen_selection.json').exists(): raise RuntimeError('Complete all validation searches in this notebook before reporting.')
manifest=read_json(PROJECT/'frozen_selection.json'); sid=manifest['selection_id']
assert manifest['protocol_id']==pid and digest_json({k:v for k,v in manifest.items() if k!='selection_id'})==sid
assert protocol['regions']==REGIONS, 'Unexpected reporting scope'
REGIONS=protocol['regions']; FITTED=protocol['models']; CANDIDATES=protocol['candidates']; PROPOSED=protocol['ensemble']['members']; ENS='ENS-Mean'
BASELINES=['MLR','PR','SVR','MLP','RBFN','GRNN','DRNN','LSTM','AT-LSTM']
MAIN=BASELINES[:6]+PROPOSED+BASELINES[6:]+[ENS]
assert set(MAIN)<=set(FITTED+[ENS]) and protocol['ensemble']['weights']==[.25]*4
FEATURES=protocol['features']; PARAMETERS=FEATURES+['TC','DO']; ID=['Station_Code','Station_Name','State','Year','Extrema_Type']
METRICS=['MSE','RMSE','R2','IA','PBIAS']; seed0=protocol['base_seed']; split_names=['train','validation','test']
if hashlib.sha256((PROJECT/'source_dataset.csv').read_bytes()).hexdigest()!=protocol['dataset_sha256']: raise ValueError('Dataset hash mismatch')
raw=pd.read_csv(PROJECT/'source_dataset.csv',dtype={'Station_Code':str,'BOD':str},keep_default_na=False)
assert len(raw)==256 and not raw.duplicated(['Station_Code','Year','Extrema_Type']).any()
numeric=raw.copy()
for col in PARAMETERS: numeric[col]=pd.to_numeric(raw[col].replace('BDL',np.nan),errors='raise')
expected={}
for r in REGIONS:
    for s,years in [('train',protocol['train_target_years']),('validation',[protocol['validation_year']]),('test',[protocol['test_year']])]:
        g=raw[(raw.State==r)&raw.Year.isin(years)]
        expected[r,s]=(g[ID].to_dict('records'),g.DO.to_numpy(float))
# C25: Independently derive the exact expected windows from the pinned source.
# Check every recorded context year, target identity and partition before reading predictions.
keys=set(raw[['Station_Code','Year','Extrema_Type']].itertuples(index=False,name=None))
window_expected=[]
for (r,s),(ids,y) in expected.items():
    for ident in ids:
        t=ident['Year']; code=ident['Station_Code']; k=ident['Extrema_Type']
        assert (code,t-1,k) in keys and (code,t,k) in keys
        window_expected.append(dict(**ident,Split=s,Input_Start_Year=t-1,Input_End_Year=t,Sequence_Length=2))
windows=pd.read_csv(PROJECT/'sequence_windows.csv',dtype={'Station_Code':str})
assert windows.to_dict('records')==window_expected, 'Sequence window identity mismatch'
assert windows.groupby('Split').size().to_dict()=={'train':expected_train,'validation':expected_holdout,'test':expected_holdout}

# %% notebook cell 22
def scores(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    assert y.ndim==1 and p.shape==y.shape and np.isfinite(y).all() and np.isfinite(p).all()
    sse=np.sum((y-p)**2); mse=sse/len(y); sst=np.sum((y-y.mean())**2)
    den=np.sum((np.abs(p-y.mean())+np.abs(y-y.mean()))**2)
    assert sst>0 and den>0 and y.sum()!=0
    return dict(MSE=float(mse),RMSE=float(np.sqrt(mse)),R2=float(1-sse/sst),IA=float(1-sse/den),PBIAS=float(100*np.sum(y-p)/y.sum()))

def path(stage,r,m,f): return PROJECT/stage/r.replace(' ','_')/m/f
missing=[]
for r in REGIONS:
    for m in FITTED:
        for i,cfg in enumerate(protocol['grids'][m]):
            for j in range(protocol['search_repeats'][m]):
                p=path('search',r,m,f'g{i:03d}_r{j+1:03d}.json')
                if not p.exists(): missing.append(str(p))
        for j in range(protocol['final_repeats'][m]):
            p=path('final',r,m,f'r{j+1:03d}.json')
            if not p.exists(): missing.append(str(p))
if missing: raise RuntimeError(f'{len(missing)} checkpoints incomplete. Examples: {missing[:5]}. Resume Notebook 1.')

search_rows=[]; ensemble_search_rows=[]; choices={}
for r in REGIONS:
    ids,y=expected[r,'validation']; choices[r]={}; members={}
    for m in FITTED:
        configs=[]
        for i,cfg in enumerate(protocol['grids'][m]):
            vals=[]; vecs=[]
            for j in range(protocol['search_repeats'][m]):
                p=path('search',r,m,f'g{i:03d}_r{j+1:03d}.json'); o=read_json(p)
                expect=dict(protocol_id=pid,stage='search',state=r,model=m,grid_index=i,config=cfg,run=j+1,seed=seed0+j)
                if any(o.get(k)!=v for k,v in expect.items()) or o['ids']!=ids or o['observed']!=y.tolist(): raise ValueError(f'Search identity mismatch {p}')
                v=np.array(o['predictions'],float); val=scores(y,v)['R2']; assert np.isclose(val,o['r2'],atol=1e-10,rtol=1e-10)
                vals.append(float(o['r2'])); vecs.append(v)
            # Use stored verified scores to preserve full-precision tie/selection semantics.
            avg=float(np.mean(vals)); configs.append((i,avg,vecs))
            search_rows.append(dict(State=r,Model=m,GridIndex=i,Config=json.dumps(cfg,sort_keys=True),MeanValR2=avg,SDValR2=np.std(vals,ddof=1) if len(vals)>1 else np.nan,SearchRuns=len(vals)))
        i,avg,vecs=max(configs,key=lambda x:x[1]); choices[r][m]=dict(config=protocol['grids'][m][i],grid_index=i,tuning_r2=avg)
        if m in PROPOSED: members[m]=vecs
    vals=[]
    for j in range(protocol['search_repeats'][PROPOSED[0]]):
        matrix=np.stack([members[m][j] for m in PROPOSED]); p=matrix.mean(axis=0)
        val=scores(y,p)['R2']; vals.append(val)
        assert scores(y,p)['MSE']<=np.mean([scores(y,v)['MSE'] for v in matrix])+1e-10
        for k,ident in enumerate(ids): ensemble_search_rows.append(dict(**ident,Run=j+1,Seed=seed0+j,Observed_DO=y[k],Predicted_DO=p[k],**{f'Pred_{m}':matrix[i,k] for i,m in enumerate(PROPOSED)}))
    avg=float(np.mean(vals)); choices[r][ENS]=dict(config=protocol['ensemble'],grid_index=0,tuning_r2=avg)
    search_rows.append(dict(State=r,Model=ENS,GridIndex=0,Config=json.dumps(protocol['ensemble'],sort_keys=True),MeanValR2=avg,SDValR2=np.std(vals,ddof=1) if len(vals)>1 else np.nan,SearchRuns=len(vals)))
    for m,c in choices[r].items():
        saved=manifest['choices'][r][m]
        assert c['config']==saved['config'] and c['grid_index']==saved['grid_index'] and np.isclose(c['tuning_r2'],saved['tuning_r2'],rtol=1e-10,atol=1e-12)
    # Winner computed using verified stored scores, exactly the training notebook's tie rule.
    assert manifest['selected'][r]==max(CANDIDATES,key=lambda m:manifest['choices'][r][m]['tuning_r2'])
search=pd.DataFrame(search_rows)
search['SelectedConfig']=[i==manifest['choices'][r][m]['grid_index'] for r,m,i in zip(search.State,search.Model,search.GridIndex)]

pred_rows=[]; metric_rows=[]; history_rows=[]
def append_results(r,m,j,seed,s,p,y,ids,n_params,epochs):
    metric_rows.append(dict(State=r,Model=m,Split=s,Run=j+1,Seed=seed,Params=n_params,Epochs=epochs,
        SelectedCandidate=(m==manifest['selected'][r]),**scores(y,p)))
    pred_rows.extend([dict(**ident,Model=m,Split=s,Run=j+1,Seed=seed,Observed_DO=float(y[k]),Predicted_DO=float(p[k])) for k,ident in enumerate(ids)])
for r in REGIONS:
    vectors={}; params={}
    for m in FITTED:
        for j in range(protocol['final_repeats'][m]):
            p=path('final',r,m,f'r{j+1:03d}.json'); o=read_json(p); seed=seed0+1000+j
            expect=dict(protocol_id=pid,selection_id=sid,stage='final',state=r,model=m,config=manifest['choices'][r][m]['config'],run=j+1,seed=seed)
            if any(o.get(k)!=v for k,v in expect.items()): raise ValueError(f'Final identity mismatch {p}')
            hist=o['history']; loss=hist.get('loss',[]); val_loss=hist.get('val_loss',[])
            assert len(loss)==len(val_loss) and np.isfinite(loss).all() and np.isfinite(val_loss).all()
            if m in PROPOSED: params[m,j]=o['params']
            for s in split_names:
                ids,y=expected[r,s]; row=o['splits'][s]; v=np.asarray(row['predictions'],float)
                if row['ids']!=ids or row['observed']!=y.tolist(): raise ValueError(f'Final record mismatch {p}')
                append_results(r,m,j,seed,s,v,y,ids,o['params'],len(loss) if loss else None)
                if m in PROPOSED: vectors[m,j,s]=v
            history_rows.extend(dict(State=r,Model=m,Run=j+1,Seed=seed,Epoch=k+1,Loss=a,ValLoss=b) for k,(a,b) in enumerate(zip(loss,val_loss)))
    for j in range(protocol['final_repeats'][ENS]):
        for s in split_names:
            ids,y=expected[r,s]; mat=np.stack([vectors[m,j,s] for m in PROPOSED]); v=mat.mean(axis=0)
            assert scores(y,v)['MSE']<=np.mean([scores(y,u)['MSE'] for u in mat])+1e-10
            append_results(r,ENS,j,seed0+1000+j,s,v,y,ids,sum(params[m,j] for m in PROPOSED),None)
pred=pd.DataFrame(pred_rows); runs=pd.DataFrame(metric_rows); histories=pd.DataFrame(history_rows)
assert not pred.duplicated(['State','Station_Code','Year','Extrema_Type','Model','Run','Split']).any()
assert np.isfinite(runs[METRICS]).all().all()
summary=runs.groupby(['State','Model','Split'],sort=False)[METRICS].agg(['mean','std']); summary.columns=['_'.join(x) for x in summary.columns]; summary=summary.reset_index()
summary=summary.merge(runs.groupby(['State','Model','Split']).size().rename('Runs').reset_index(),on=['State','Model','Split'],validate='one_to_one')
summary['SelectedCandidate']=[m==manifest['selected'][r] for r,m in zip(summary.State,summary.Model)]
summary['TuningValR2']=[manifest['choices'][r][m]['tuning_r2'] for r,m in zip(summary.State,summary.Model)]
test=summary[(summary.Split=='test')&summary.Model.isin(MAIN)].copy(); assert len(test)==len(REGIONS)*len(MAIN)
print('Verified final fits:',sum(protocol['final_repeats'][m] for m in FITTED)*len(REGIONS),'| predictions:',len(pred),'| metric rows:',len(runs))
display(test.round(4))

# %% notebook cell 24
OUT=PROJECT/('manuscript_outputs' if RUN_MODE=='FULL' else 'SMOKE_NOT_FOR_PUBLICATION'); OUT.mkdir(exist_ok=True)
stat=[]
for r in REGIONS:
    for c in PARAMETERS:
        x=numeric.loc[numeric.State==r,c].dropna(); sd=x.std(ddof=1)
        stat.append(dict(State=r,Parameter=c,n=len(x),Max=x.max(),Min=x.min(),Mean=x.mean(),Median=x.median(),SD=sd,CV=np.nan if c in ['Temperature','pH'] or x.mean()==0 else sd/x.mean(),Skewness=x.skew()))
statistics=pd.DataFrame(stat)
train=numeric[numeric.Year.isin(protocol['train_years'])]
corr= pd.concat([g[PARAMETERS].corr().assign(Region=r).reset_index(names='Parameter') for r,g in [('Pooled',train)]+[(r,train[train.State==r]) for r in REGIONS]],ignore_index=True)
rules=pd.read_csv(PROJECT/'training_preprocessing_rules.csv'); audit=pd.read_csv(PROJECT/'preprocessing_changes.csv',dtype={'Station_Code':str})
# Recompute IQR statistics independently from raw training values to verify exported rules.
for row in rules.itertuples(index=False):
    x=train.loc[train.State==row.State,row.Parameter].dropna(); q1,q3=x.quantile([.25,.75]); lo=q1-1.5*(q3-q1); hi=q3+1.5*(q3-q1)
    np.testing.assert_allclose([row.Q1,row.Q3,row.Lower,row.Upper,row.InlierMean],[q1,q3,lo,hi,x[x.between(lo,hi)].mean()],rtol=1e-10,atol=1e-10)
assert len(rules)==len(REGIONS)*len(FEATURES)
processed=pd.read_csv(PROJECT/'processed_inputs.csv',dtype={'Station_Code':str}); assert len(processed)==expected_raw
# Verify every processed value independently (including BDL exemption), and ensure DO untouched.
merged=numeric[numeric.State.isin(REGIONS)].merge(processed,on=ID,suffixes=('_raw','_processed'),validate='one_to_one'); assert len(merged)==expected_raw
np.testing.assert_array_equal(merged.DO_raw,merged.DO_processed)
for r in REGIONS:
    for c in FEATURES:
        mask=merged.State==r; original=merged.loc[mask,c+'_raw'].to_numpy(float); missing_bdl=np.isnan(original); v=np.where(missing_bdl,protocol['bdl_value'],original)
        rule=rules[(rules.State==r)&(rules.Parameter==c)].iloc[0]
        if protocol['outlier_policy']=='iqr_mean': v=np.where(((v<rule.Lower)|(v>rule.Upper))&~missing_bdl,rule.InlierMean,v)
        np.testing.assert_allclose(v,merged.loc[mask,c+'_processed'],rtol=1e-10,atol=1e-10)

# Fixed original table numbering used in filenames, not new LaTeX counters.
TABLE_MODELS=['PR','SVR','MLP','RBFN','GRNN','RNN','DRNN','LSTM','AT-LSTM','GRU','GRU-LSTM','Bi-GRU']
tables={}
def latex_escape(s):
    return str(s).replace('\\',r'\textbackslash{}').replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
def write_table(name,df,caption,*,formats=None,bold=None):
    df=df.copy(); tables[name]=df; df.to_csv(OUT/(name+'.csv'),index=False)
    formats=formats or {}; bold=bold or set(); headers=list(df.columns)
    spec='l'+'r'*(len(headers)-1)
    lines=[r'\begin{table}[!htbp]',r'\centering',r'\caption{'+latex_escape(caption)+r'}',r'\label{tab:'+name.replace('_','-')+r'}',r'\scriptsize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{'+spec+'}',r'\toprule',' & '.join(latex_escape(x) for x in headers)+r' \\',r'\midrule']
    for i,row in enumerate(df.itertuples(index=False,name=None)):
        vals=[]
        for c,v in zip(headers,row):
            if pd.isna(v): txt='--'
            elif c in formats: txt=formats[c](v)
            elif isinstance(v,(float,np.floating)): txt=f'{v:.3f}'
            else: txt=latex_escape(v)
            if (i,c) in bold: txt=r'\textbf{'+txt+'}'
            vals.append(txt)
        lines.append(' & '.join(vals)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (OUT/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
def compact_stat(v):
    return (r'$%.3g\times10^{%d}$' % (v/10**math.floor(math.log10(abs(v))),math.floor(math.log10(abs(v)))) if abs(v)>=1e5 else f'{v:.2f}')
# C25: Add a distinct distribution table for model windows; source descriptive
# statistics still describe all 256 raw records, not overlapping windows.
counts=windows.groupby(['State','Split']).size().unstack().reindex(REGIONS)
counts=counts[['train','validation','test']].rename(columns={'train':'Training','validation':'Validation','test':'Test'})
counts['Total']=counts.sum(axis=1)
counts.loc['Total']=counts.sum(axis=0)
write_table('Sequence_distribution',counts.reset_index(),'Distribution of two-year sequences by target year')
windows.to_csv(OUT/'sequence_windows.csv',index=False)
write_table('Table_02_descriptive_statistics',statistics,'State-wise descriptive statistics prior to preprocessing',formats={k:compact_stat for k in ['Max','Min','Mean','Median','SD']})
pooled=corr[corr.Region=='Pooled'].drop(columns='Region'); write_table('Table_03_training_correlation',pooled,'Pearson correlation matrix, all-state training source records only')
for r in REGIONS: write_table('Correlation_'+r.replace(' ','_'),corr[corr.Region==r].drop(columns='Region'),'Training-only Pearson correlations: '+r)
short={'Uttar Pradesh':'UP','Bihar':'Bihar','West Bengal':'WB'}
wide_rules=rules.pivot(index='Parameter',columns='State',values=['Lower','Upper']).reindex(FEATURES)
wide_rules=wide_rules.reindex(columns=pd.MultiIndex.from_tuples([(k,r) for r in REGIONS for k in ['Lower','Upper']]))
wide_rules.columns=[short[r]+' '+k for k,r in wide_rules.columns]; write_table('Table_04_IQR_thresholds',wide_rules.reset_index(),'Training-fitted IQR fences by region')
for num,m in enumerate(TABLE_MODELS,5):
    df=search[search.Model==m]; cfgs=protocol['grids'][m]; result=[]; bold=set()
    for i,cfg in enumerate(cfgs):
        row=dict(cfg)
        for r in REGIONS:
            x=df[(df.State==r)&(df.GridIndex==i)].iloc[0]; row[short[r]]=x.MeanValR2
            if x.SelectedConfig: bold.add((i,short[r]))
        result.append(row)
    write_table(f'Table_{num:02d}_{m}_validation',pd.DataFrame(result),f'{m}: mean validation R2 by configuration',bold=bold)
sel=pd.DataFrame([{ 'State':r,'Selected candidate':manifest['selected'][r],**{m:manifest['choices'][r][m]['tuning_r2'] for m in CANDIDATES}} for r in REGIONS]); write_table('Candidate_selection',sel,'Validation-based regional selection including ENS-Mean')
# Table 17 split into readable regional panels, with mean and run SD separately, same 14 methods.
for r in REGIONS:
    x=test[test.State==r].set_index('Model').reindex(MAIN); assert not x.Runs.isna().any()
    frame=x[['Runs']+[k+'_mean' for k in METRICS]].rename(columns={k+'_mean':k for k in METRICS}).reset_index()
    frame['Validation selected']=np.where(frame.Model==manifest['selected'][r],'Yes','')
    write_table('Table_17_'+short[r]+'_mean',frame,'Test performance in '+r+' (mean over runs)')
    frame=x[['Runs']+[k+'_std' for k in METRICS]].rename(columns={k+'_std':k for k in METRICS}).reset_index()
    write_table('Table_17_'+short[r]+'_SD',frame,'Test metric standard deviations across runs in '+r)
# Additional diagnostic: training mean for each extrema type; not a competing selection candidate.
diag=[]
for r in REGIONS:
    a=numeric[(numeric.State==r)&numeric.Year.isin(protocol['train_target_years'])].groupby('Extrema_Type').DO.mean(); b=numeric[(numeric.State==r)&(numeric.Year==protocol['test_year'])]
    diag.append(dict(State=r,**scores(b.DO,b.Extrema_Type.map(a))))
write_table('Extrema_type_diagnostic',pd.DataFrame(diag),'Training-only extrema-type mean diagnostic')
for name,df in {'validation_search':search,'ensemble_selection_predictions':pd.DataFrame(ensemble_search_rows),'predictions':pred,'run_metrics':runs,'loss_history':histories,'summary_all_models':summary,'manuscript_test_results':test,'selected_regional_results':test[test.SelectedCandidate],'preprocessing_changes':audit,'training_preprocessing_rules':rules}.items():
    df.to_csv(OUT/(name+'.csv'),index=False)

# %% notebook cell 26
def exact_signed_rank(d):
    d=np.asarray(d,float); d=d[np.abs(d)>1e-12]; n=len(d)
    if n==0: return 0.,1.,0
    ranks=rankdata(np.abs(d),method='average'); obs=abs(float(np.dot(np.sign(d),ranks)))
    null=np.array([abs(float(np.dot(s,ranks))) for s in product([-1,1],repeat=n)])
    return float(min(ranks[d>0].sum(),ranks[d<0].sum())),float(np.mean(null>=obs-1e-12)),n
assert exact_signed_rank([1,2,3,4,5])[1]==.0625
assert exact_signed_rank([0,0])[1]==1

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p,kind='stable'); result=np.empty(len(p)); result[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order])); return result
err=pred[(pred.Split=='test')&pred.Model.isin(MAIN)].copy(); err['AE']=abs(err.Observed_DO-err.Predicted_DO)
station=err.groupby(['State','Model','Station_Code'],as_index=False).AE.mean(); contrasts=[]; differences=[]
for r in REGIONS:
    m=manifest['selected'][r]; a=station[(station.State==r)&(station.Model==m)].set_index('Station_Code').AE
    for b in BASELINES:
        z=station[(station.State==r)&(station.Model==b)].set_index('Station_Code').AE
        assert set(a.index)==set(z.index); d=z.reindex(a.index)-a # positive means lower candidate MAE
        w,p,n=exact_signed_rank(d)
        contrasts.append(dict(State=r,Candidate=m,Baseline=b,Stations=len(d),Nonzero=n,W=w,p_raw=p,Median_AE_improvement=float(d.median()),Mean_AE_improvement=float(d.mean())))
        differences.extend(dict(State=r,Candidate=m,Baseline=b,Station_Code=k,AE_improvement=v) for k,v in d.items())
wil=pd.DataFrame(contrasts); wil['p_Holm_scope']=holm(wil.p_raw); wil['p_Holm_within_region']=wil.groupby('State',sort=False).p_raw.transform(holm)
wil['Significant_scope_0_05']=wil.p_Holm_scope<.05
write_table('Wilcoxon_station_exploratory',wil,'Exploratory station-level signed-rank comparisons (two-sided)')
pd.DataFrame(differences).to_csv(OUT/'Wilcoxon_station_differences.csv',index=False)

# %% notebook cell 28
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110,'pdf.fonttype':42,'svg.fonttype':'none'})

# Use unique model colors and markers so different models remain distinguishable.
model_colors={m:plt.get_cmap('tab20')(i) for i,m in enumerate(MAIN)}
model_markers={m:['o','s','^','v','P','X','<','>','h','p','8','*','d','D'][i] for i,m in enumerate(MAIN)}
def save(fig,name):
    if RUN_MODE!='FULL': fig.text(.5,.01,'SMOKE — NOT FOR PUBLICATION',ha='center',fontsize=9,color='firebrick')
    for ext in ['pdf','svg','png']: fig.savefig(OUT/(name+'.'+ext),dpi=600 if ext=='png' else None,bbox_inches='tight')
    plt.close(fig)

for r in REGIONS:
    tag=short[r]; x=test[test.State==r].set_index('Model').reindex(MAIN); winner=manifest['selected'][r]
    fig,axes=plt.subplots(1,len(FEATURES),figsize=(9,3.2))
    units={'Temperature':'°C','pH':'','EC':'µS/cm','BOD':'mg/L'}
    for ax,c in zip(axes,FEATURES):
        rawx=train.loc[train.State==r,c].dropna(); pr=processed.loc[(processed.State==r)&(processed.Split=='train'),c]
        ax.boxplot([rawx,pr]); ax.set_xticks([1,2],['Raw','Processed'],rotation=20); ax.set_title(c); ax.set_ylabel(units[c])
    fig.suptitle(r+' — training-only outlier assessment'); fig.tight_layout(); save(fig,'Fig_08_'+tag+'_boxplots')
    # Radar normalization: model-wise test metric means, not per-seed selection.
    arr=x[[k+'_mean' for k in METRICS]].to_numpy(); arr[:,4]=abs(arr[:,4]); arr[:,[0,1,4]]*=-1
    lo=arr.min(axis=0); hi=arr.max(axis=0); normalized=np.divide(arr-lo,hi-lo,out=np.ones_like(arr),where=hi>lo)
    ang=np.linspace(0,2*np.pi,len(METRICS),endpoint=False); closed=np.r_[ang,ang[0]]
    fig,ax=plt.subplots(figsize=(7.4,5.4),subplot_kw={'projection':'polar'})
    for i,m in enumerate(MAIN): ax.plot(closed,np.r_[normalized[i],normalized[i,0]],label=m,color=model_colors[m],linewidth=2.3 if m==winner else .9,linestyle='--' if m==ENS else '-',alpha=1 if m==winner else .78)
    ax.set_xticks(ang,['MSE','RMSE','R²','IA','|PBIAS|']); ax.set_ylim(0,1); ax.set_title(r+' — normalized test metrics',pad=20); ax.legend(loc='upper left',bbox_to_anchor=(1.12,1),fontsize=8); save(fig,'Fig_09_'+tag+'_radar')
    # Taylor coordinates for all model run-1 predictions; undefined correlation omitted.
    p=pred[(pred.State==r)&(pred.Split=='test')&(pred.Run==1)&pred.Model.isin(MAIN)].copy()
    y=np.asarray(expected[r,'test'][1],float); sd=float(y.std(ddof=0)); pts=[]; omitted=[]
    for m in MAIN:
        q=p[p.Model==m]; v=q.Predicted_DO.to_numpy(float); np.testing.assert_array_equal(q.Observed_DO,y)
        std=v.std(ddof=0); centered=np.sqrt(np.mean(((v-v.mean())-(y-y.mean()))**2))
        rho=float(np.corrcoef(y,v)[0,1]) if std>1e-12 else np.nan
        if np.isfinite(rho):
            rho=float(np.clip(rho,-1,1)); np.testing.assert_allclose(centered,np.sqrt(max(0,sd**2+std**2-2*sd*std*rho)),atol=1e-9)
        else: omitted.append(m)
        pts.append(dict(Model=m,SD=std,Correlation=rho,CenteredRMSE=centered))
    coords=pd.DataFrame(pts); coords.to_csv(OUT/('Taylor_coordinates_'+tag+'.csv'),index=False)
    maxstd=max(sd,coords.SD.max())*1.22; fig,ax=plt.subplots(figsize=(8,5),subplot_kw={'projection':'polar'})
    ax.set_thetamin(0); ax.set_thetamax(180); ax.set_ylim(0,maxstd)
    rhos=np.array([1,.95,.9,.8,.6,.4,.2,0,-.2,-.4,-.6,-.8,-1]); ax.set_xticks(np.arccos(rhos),[str(x) for x in rhos]); ax.set_xlabel('Standard deviation (mg/L)');
    th,rr=np.meshgrid(np.linspace(0,np.pi,180),np.linspace(0,maxstd,150)); crmse=np.sqrt(np.maximum(0,sd**2+rr**2-2*sd*rr*np.cos(th)))
    cs=ax.contour(th,rr,crmse,levels=5,linewidths=.7,alpha=.6); ax.clabel(cs,fontsize=7,fmt='%.1f')
    ax.scatter(0,sd,marker='*',s=90,color='black',label='Observed',zorder=5)
    for i,row in enumerate(coords.itertuples(index=False)):
        if np.isfinite(row.Correlation): ax.scatter(np.arccos(row.Correlation),row.SD,s=55 if row.Model==winner else 23,marker=model_markers[row.Model],color=model_colors[row.Model],label=row.Model,zorder=4)
    ax.set_title(r+' — Taylor diagram (run 1)\nCorrelation coefficient along arc; contours: centered RMSE',pad=20); ax.legend(loc='upper left',bbox_to_anchor=(1.08,1.03),fontsize=7)
    if omitted: fig.text(.06,.03,'Undefined correlation (constant predictions): '+', '.join(omitted),fontsize=8)
    save(fig,'Fig_10_'+tag+'_Taylor')
    q=p[p.Model==winner].copy().sort_values(['Station_Code','Extrema_Type']); labels=q.Station_Code+'\n'+q.Extrema_Type.map({'MIN_MAX':'DO max','MAX_MIN':'DO min'})
    fig,ax=plt.subplots(figsize=(8,3.7)); k=np.arange(len(q)); ax.plot(k,q.Observed_DO,'o-',label='Reported DO'); ax.plot(k,q.Predicted_DO,'s--',label=winner); ax.set_xticks(k,labels,rotation=35,ha='right'); ax.set_ylabel('DO (mg/L)'); ax.set_xlabel('Station code and DO extrema type'); ax.set_title(r+' — validation-selected method, run 1'); ax.legend(); fig.tight_layout(); save(fig,'Fig_11_'+tag+'_prediction')
    # Selected candidate loss, or constituent losses if ensemble selected.
    model_list=PROPOSED if winner==ENS else [winner]
    fig,ax=plt.subplots(figsize=(6,3.5))
    for m in model_list:
        q=histories[(histories.State==r)&(histories.Model==m)&(histories.Run==1)]
        if not q.empty: ax.plot(q.Epoch,q.Loss,label=m+' train'); ax.plot(q.Epoch,q.ValLoss,'--',label=m+' validation')
    ax.set(xlabel='Epoch',ylabel='MSE (scaled DO)',title=r+' — predetermined run 1'); ax.legend(fontsize=7); fig.tight_layout(); save(fig,'Loss_'+tag)

# %% notebook cell 30
if EXPORT_EXCEL:
    try:
        with pd.ExcelWriter(OUT/'Manuscript_tables.xlsx') as writer:
            for i,(name,df) in enumerate(tables.items()): df.to_excel(writer,sheet_name=f'{i+1:02d}_{name}'[:31],index=False)
            test.to_excel(writer,sheet_name='All_test_metrics',index=False)
            search.to_excel(writer,sheet_name='Validation_grid',index=False)
    except ImportError as exc: print('Excel engine not installed; CSV and LaTeX saved:',exc)
notes=f'''Mode: {RUN_MODE}\nProtocol ID: {pid}\nSelection ID: {sid}\nDataset SHA-256: {protocol['dataset_sha256']}\nSelected candidates: {manifest['selected']}\n\nTable numbers follow the old manuscript; Table 17 is split into regional mean/SD panels. MSE in (mg/L)^2, RMSE in mg/L, PBIAS (%) = 100 sum(observed-predicted)/sum(observed). SD is run-to-run variability, unavailable for a deterministic single fit. Bold in tuning tables denotes full-precision validation-selected configuration. Figures 10–11 and losses use final run 1. Radar uses within-state min/max normalized means; correlated axes do not constitute independent evidence. Wilcoxon comparisons use station-average absolute errors over both extrema and all available seeds; signed ranks use exact sign enumeration and Holm correction across all {len(wil)} comparisons in this scope (recompute across 27 if combining separate regional reports). Station independence is not assured; report as exploratory, not proof of superiority. Fixed two-year windows: {expected_train} training targets (2014–2018), {expected_holdout} validation targets (2019), {expected_holdout} test targets (2020); source statistics and predictor preprocessing use the original annual records. Classical inputs use the same lag/current values flattened in chronological order. Two-year recurrence permits short historical dependence, not long-term memory claims. ADF is omitted: station-wise annual series are short, and pooling independent extrema or stations does not establish stationarity. 2020 is a previously inspected retrospective holdout. BDL is a zero approximation, not observed zero. IQR replacement is a modelling assumption; use a separately planned no-replacement sensitivity run if needed.\n'''
(OUT/'REPORT_NOTES.txt').write_text(notes,encoding='utf-8')
import shutil, zipfile
for name in ['protocol.json','frozen_selection.json','source_dataset.csv','progress.csv']:
    shutil.copy2(PROJECT/name,OUT/name)
(OUT/'report_manifest.json').write_text(json.dumps(dict(protocol_id=pid,selection_id=sid,mode=RUN_MODE,files=sorted(p.name for p in OUT.iterdir() if p.is_file() and p.name!='report_manifest.json')),indent=2),encoding='utf-8')
print('Report saved:',OUT.resolve()); print('Mode:',RUN_MODE); display(test[test.SelectedCandidate].round(4)); display(wil.round(4))

# %% notebook cell 32
INCLUDE_CHECKPOINTS = True
archive=PROJECT.parent/(PROJECT.name+'_report_bundle.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for p in sorted(OUT.rglob('*')):
        if p.is_file(): z.write(p,p.relative_to(PROJECT))
    if INCLUDE_CHECKPOINTS:
        for folder in ['search','final']:
            for p in sorted((PROJECT/folder).rglob('*.json')): z.write(p,p.relative_to(PROJECT))
        for name in ['protocol.json','frozen_selection.json','source_dataset.csv','progress.csv','training_preprocessing_rules.csv','preprocessing_changes.csv','processed_inputs.csv','sequence_windows.csv']:
            z.write(PROJECT/name,name)
print('ZIP bundle:',archive)
# C28: Archive is a regular local file.
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None, 'ZIP integrity check failed'
print('COMPLETE:',SELECT_STATE,'|',RUN_MODE)
print('Local report ZIP:', archive.resolve())

