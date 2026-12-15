# Verification and reproducibility record

## Completed FULL experiments

All three user-supplied C38 FULL report archives (UP, Bihar and West Bengal) were inspected for this GitHub release. The Bihar complete workspace archive contains the FULL report as a nested ZIP. The supplied reports record TensorFlow 2.21.0, Keras 3.13.2, two Tesla T4 devices and a passed exact SMOKE preflight. See `run_manifests.json` for the exact reported environments, hashes and execution plans.

Release checks performed:

- All three outer and all six nested training report ZIPs passed integrity checks; nested archive hashes match the manifests.
- All six Python modules and the dataset match their copies in all three FULL reports byte-for-byte; their hashes match the manifests. The original C38 release checksum list also passed.
- All 320 SA-CRE prediction rows (100 UP, 100 Bihar, 120 WB) were independently recomputed from saved base predictions, category parameters and station offsets. Maximum absolute discrepancy: 1.776e-15.
- All 30 SA-CRE run-level metric rows were recalculated; maximum absolute discrepancy: 7.105e-15. Means and sample standard deviations agree with the supplied comparison tables at absolute tolerance 1e-12.
- Each region has 36 calibration candidates. The combined CSV contains all 81 comparison/diagnostic rows. The frozen selections are retained in `selected_configurations.json`.
- Notebook structure validated; all Python cells and embedded Python sources parsed; embedded data and sources match the standalone copies. Only the opening explanatory text and final download convenience code differ from the original C38 notebook. All other executable cells remain unchanged. The revised notebook was not retrained for this release.

## Interpretation and limitations

These are integrity and numerical consistency checks on saved outputs, not a new FULL GPU experiment or an independent evaluation on unseen data. The execution manifests record a passed finite preflight, not a proof of exact single- versus dual-GPU FULL equivalence. No measured speedup or guaranteed bitwise reproducibility is claimed. Earlier C38 verification documented CPU SMOKE tests and archive-based replay; those earlier tests are not new tests of this release.

The 2020 holdout was examined repeatedly during method development; the reported comparison is retrospective. The benchmarks and proposed ensemble have different development/training budgets. The V6 final fit uses data through 2018, while the OOF training expands through the preceding year. The station sample is small and spatial dependence limits inference. Statistical superiority is not established. Stronger historical controls, including previous-year persistence, outperform SA-CRE in all three regions. The historical extrema-mean diagnostic is in `test_comparison.csv` but absent from inherited `all_run_metrics.csv`; the scientific code is intentionally unchanged to preserve the original experiment fingerprints.

The original complete FULL report ZIPs (with per-run predictions, detailed metrics, nested checkpoints and sources) are available as a separate optional release bundle. For exact archive-based replay, extract the original nested V3 and V6 source reports for the desired region and use the documented reuse flags. Fresh independent execution does not require those reports.
