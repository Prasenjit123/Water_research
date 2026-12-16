# Dissolved Oxygen Estimation in the Ganges River: A Station-Aware Recurrent Ensemble Approach

This repository provides the complete implementation and reproducibility materials for **SA-CRE**, a region-specific recurrent ensemble for estimating annual dissolved oxygen (DO) extrema in the Ganges River across Uttar Pradesh, Bihar and West Bengal. The scientific implementation is frozen at C38 (V8), the version used in the three reported FULL experiments.

## Quick start: Kaggle

1. Download [`Ganges_DO_SACRE_Optimized_Kaggle.ipynb`](Ganges_DO_SACRE_Optimized_Kaggle.ipynb) and import it into Kaggle as a notebook.
2. Enable an NVIDIA GPU accelerator (the reported runs used two Tesla T4 GPUs). The notebook verifies actual TensorFlow GPU computation. No separate data upload, previous experiment, pretrained model or GitHub connection is needed.
3. Edit **only the first code cell**:

   ```python
   STATE = "Uttar Pradesh"  # Uttar Pradesh, Bihar, West Bengal
   MODE = "SMOKE"           # SMOKE or FULL
   USE_BOTH_GPUS_WHEN_VERIFIED = True
   ```

4. Run All. Repeat for the three states and two modes. Use SMOKE solely to check execution; only FULL results belong in the paper. For fresh runs leave all reuse and recovery fields empty. For conservative reproduction use `USE_BOTH_GPUS_WHEN_VERIFIED = False`; exact numerical agreement is not guaranteed across environments.

The final report is saved at:

```text
/kaggle/working/Ganga_DO_experiments/C38_sacre_optimized_<state_slug>_<mode>/complete_report.zip
```

The state slugs are `uttar_pradesh`, `bihar`, `west_bengal`; the mode slug is `smoke` or `full`. The notebook also exposes a copy of the report at the working directory root for downloading. If the link gives a 404, use Kaggle's Output panel. Download the report and the separate checkpoint snapshot before ending the session; working storage is temporary. Existing completed reports are protected against overwrite. An interrupted FULL run may require multiple sessions; preserve and restore a matching checkpoint snapshot. No retraining is needed simply to download a completed report.

## Standalone execution (Linux / WSL2)

The same Python modules are supplied separately for inspection and command-line execution. A compatible NVIDIA driver and TensorFlow CUDA runtime are required. The actual reported software versions are listed below. Install dependencies in an isolated environment:

```bash
python -m pip install -r requirements-gpu.txt
python run_pipeline.py --state "Uttar Pradesh" --mode SMOKE
python run_pipeline.py --state "Uttar Pradesh" --mode FULL
```

Use `--single-gpu` to disable parallel GPU scheduling. `--allow-cpu-smoke` is a reduced-budget CPU development check, not a publication experiment. `--reuse-v3 PATH --reuse-v6 PATH` optionally replays compatible source-report archives; leave these unset for fresh execution. `--restore-backup PATH` restores a matching incomplete C38 snapshot into an empty run directory. The notebook exposes these options in its first cell. Optional private Kaggle remote backup requires a separately configured private dataset and authentication; local backup alone does not survive deletion of the working directory.

## Data and evaluation protocol

The dataset is a corrected transcription of annual extrema from the Central Pollution Control Board (CPCB), National Water Quality Monitoring Programme annual tables, 2013–2020. The exact input CSV is [`Ganga_River_CPCB_2013_2020.csv`](Ganga_River_CPCB_2013_2020.csv): 256 records at 16 monitoring stations (5 UP, 5 Bihar, 6 West Bengal). SHA-256: `ebbdf8d833d175452860ce2defcade1564288d2a614e71178c72e393db7f6001`.

The four predictors are temperature, pH, electrical conductivity (EC), and biochemical oxygen demand (BOD); total coliform is excluded. Each example consists of two consecutive years from the same station and extrema category. Recurrent inputs have shape `(2, 4)`; classical models use the flattened eight-feature representation. The two categories are `MIN_MAX` (minimum predictor extrema and maximum DO) and `MAX_MIN` (maximum predictor extrema and minimum DO). These independently reported extrema are not simultaneous measurements. Station 1062's 2020 minimum BOD below detection limit is encoded as a zero lower bound, not a measured zero. Training-only IQR mean replacement and MinMax scaling are used. IQR-based replacement is a modeling decision, not evidence that reported extrema were incorrect.

| Partition | Target years | UP | Bihar | West Bengal |
|---|---|---:|---:|---:|
| Benchmark training | 2014–2018 | 50 | 50 | 60 |
| Benchmark validation | 2019 | 10 | 10 | 12 |
| Retrospective test | 2020 | 10 | 10 | 12 |

2013 provides the initial lagged inputs. The ensemble uses expanding-window development predictions for 2016–2019; calibration is selected using 2017–2019 with earlier out-of-fold observations only. The final ensemble base networks fit through 2018. **This is current-year DO estimation using current and lagged water-quality covariates, not an operational one-year-ahead forecast.**

## Method

SA-CRE retains four recurrent architectures: RNN, GRU, GRU-LSTM and Bi-GRU. The mean of their outputs, $p$, is the input to an extrema-specific affine calibration followed by a regularized station residual correction:

$$p=\frac{1}{4}\sum_{m=1}^{4}\hat y_m,\qquad z=p+b_c+(a_c-1)(p-\mu_c).$$

$$\hat y_{s,c}=z+\delta_{s,c},\qquad \delta_{s,c}=\frac{n_{s,c}}{n_{s,c}+\kappa}(\bar r_{s,c}-\bar r_c).$$

Here $c$ denotes the extrema category, $s$ the monitoring station, and $r=y-z$ the historical out-of-fold residual. Counts are distinct historical observations, not random-seed repetitions. The station adjustment can be disabled and unseen station offsets default to zero. The calibration search contains 36 fixed candidates: three bias shrinkage factors (0.5, 0.75, 1), separate affine slopes with penalties (0.25, 1, 4) or a shared slope with penalty 1, and station shrinkage disabled or $\kappa\in\{2,4\}$. The base configuration is selected before the calibration search; selection is sequential, not jointly optimized. No 2020 scores enter the implemented configuration selection rules.

The 13 independently tuned comparison models are MLR, PR, SVR, MLP, RBFN, GRNN, RNN, GRU, GRU-LSTM, Bi-GRU, DRNN, LSTM and AT-LSTM. The uncalibrated original recurrent mean, V6 and V7 controls, and historical DO controls are reported separately. No comparator or historical forecast is used as a base learner in SA-CRE.

## Recorded FULL results

The following results are from the three completed C38 reports, not SMOKE estimates. R² is the mean ± sample SD of ten run-level SA-CRE metrics; other displayed metrics are means. Best comparator is chosen among the original 13 individual learning models by mean MSE.

| State | Best original model | Best original R² | SA-CRE R² | SA-CRE MSE | SA-CRE RMSE | SA-CRE IA | SA-CRE PBIAS (%) | Persistence R² |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Uttar Pradesh | GRNN | 0.6602 | 0.7130 ± 0.0062 | 1.8187 | 1.3485 | 0.8900 | 8.4892 | 0.8982 |
| Bihar | DRNN | 0.7535 | 0.7694 ± 0.0179 | 1.4823 | 1.2167 | 0.9089 | -6.7858 | 0.8182 |
| West Bengal | Bi-GRU | 0.7804 | 0.8048 ± 0.0140 | 1.9978 | 1.4126 | 0.9368 | 3.8849 | 0.9428 |

See [`full_results.csv`](full_results.csv) for all 27 comparison and diagnostic configurations per state, including mean and standard deviation of the five metrics. PBIAS is `100 * sum(observed - predicted) / sum(observed)`; lower absolute bias is preferred. Deterministic models have undefined run SD, represented by a blank. Seed variability is not uncertainty from environmental sampling.

## Reproducibility and computational settings

- Recorded FULL environment: Python 3.13.16, TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, SciPy 1.16.3, two Tesla T4 GPUs, NVIDIA driver 580.178.04. Exact manifests are supplied; the dependency file is an installation specification, not a fully locked environment.
- FULL per state: 1,519 benchmark search fits, 95 benchmark final fits, 240 temporal ensemble development fits, 10–20 final joint fits. SA-CRE requires no additional recurrent fits. GPU scheduling uses independent jobs and a validation-only numerical preflight, not distributed gradients or mixed precision. A finite preflight cannot guarantee bitwise equivalence or a particular speedup.
- The output ZIP contains full comparison tables, predictions, metrics, calibration folds and rankings, selected parameters, history controls, exploratory station-level comparisons, source code, dataset and original nested reports. Checkpoints are saved periodically. The optional separate FULL report bundle preserves the original results for archival review.

## Repository files

| File | Purpose |
|---|---|
| `Ganges_DO_SACRE_Optimized_Kaggle.ipynb` | Self-contained Kaggle implementation |
| `run_pipeline.py` | Standalone orchestration |
| `benchmark_v3.py` | Original 13-model benchmark and equal-weight ensemble |
| `diversity_recurrent.py` | Four-member recurrent training and temporal development |
| `v7_calibration.py` | Affine calibration control |
| `sacre_calibration.py` | Proposed station-aware calibration |
| `optimized_execution.py` | Independent GPU scheduling and checkpoint handling |
| `requirements-gpu.txt` | Installation dependencies |
| `Ganga_River_CPCB_2013_2020.csv` | Exact study dataset |
| `full_results.csv` | All three FULL comparison tables |
| `run_manifests.json` | Recorded environments and source/report fingerprints |
| `selected_configurations.json` | Frozen regional configurations |
| `VALIDATION.md` | Release verification and limitations |
| `SHA256SUMS.txt` | Release file checksums |

## Limitations

The 2020 test year was repeatedly examined during method development, so these results are **retrospective**, not independent confirmation of generalization. SA-CRE has lower mean MSE than the original learning models in all three regions but is outperformed by simple historical station-mean and persistence controls; these use previous observed DO, which is additional information relative to the original four-predictor benchmarks and available to station calibration. Overall R² can be influenced by the separation of minimum and maximum DO. Station-level statistical tests are exploratory, and significant superiority is not established. The base-model training budgets and validation protocols differ between the original benchmarks and the proposed ensemble. No claim of novel fundamental shrinkage mathematics, guaranteed prediction superiority or generalization to unseen stations is made. Further evaluation on independent years is required.

## Citation and data acknowledgement

Please cite the associated manuscript when bibliographic details are available and acknowledge CPCB as the source of the underlying monitoring data. Cite the exact repository release or commit used in an experiment. No journal DOI or software license is assigned in this release. Code and data redistribution terms should be confirmed with the authors and the relevant data provider; no new license is asserted by this README.
