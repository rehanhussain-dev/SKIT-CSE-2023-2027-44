# VHR-YieldNet

**Farm Yield Prediction using Very High Spatial Resolution Data**

VHR-YieldNet is a final-year project investigating the integration of satellite vegetation observations, temporal deep learning and process-based crop simulation for farm-level yield prediction. The intended approach combines very-high-resolution satellite inputs, an LSTM growth-trajectory model and WOFOST crop-growth simulations through physics-informed learning.

This repository documents the WOFOST and temporal LSTM development work. The current implementation includes a locally tested native-resolution NDVI forecasting pipeline and WOFOST diagnostic experiments. Validated super-resolution inputs and joint yield prediction are not yet implemented in this pipeline.

**Development snapshot:** 24 November 2026 (week of 23–29 November 2026).

## Current development status

| Component | Status |
| --- | --- |
| WOFOST 7.2 engine and weather integration | Implemented; regional calibration pending |
| Soil and crop-management configuration | Representative test configuration available |
| Field-level satellite vegetation-index extraction | Implemented and locally tested |
| Supervised temporal sequence preparation | Implemented and numerically verified |
| LSTM training and checkpoint selection | Implemented and locally tested |
| Persistence and ridge-regression benchmarks | Implemented and evaluated |
| Validated 2.5 m super-resolution inputs | Pending |
| Wheat growth and measured yield validation | Pending |
| Physics-informed WOFOST–LSTM joint training | Planned |
| Threshold testing and explainability | Planned |

## Methodology

### Satellite preprocessing

The current satellite data consist of weekly Sentinel-2 composite exports for one field (`farmA`) in the Jhunjhunu region of Rajasthan, India. The exports have a nominal 10 m pixel grid; this does not imply that every source band has native 10 m resolution. The crop identity of this field is unverified.

The previous vegetation-index extraction included pixels outside the farm polygon because the exported rasters covered a buffered rectangular region. The improved extraction uses a pixel-centre polygon mask in the raster coordinate system, checks finite NDVI, NDRE and SI values, and retains observations with at least 80% valid field-pixel coverage. The coverage threshold is an experimental quality-control choice, not a guarantee of cloud-free observations.

| Dataset statistic | Value |
| --- | ---: |
| Exported composite rasters | 183 |
| Field pixel centres per raster | 227 |
| Accepted observations | 178 |
| Rejected observations | 5 |
| Seasons represented in accepted observations | 10 |

The corrected dataset is stored in `s2_field_vegetation_indices_timeseries.csv`. It retains quality flags, field coverage, source filenames, crop-identity status and vegetation-index statistics. The original `s2_vegetation_indices_timeseries.csv` is preserved for historical comparison.

### Temporal LSTM dataset

The exploratory task is to predict the next weekly NDVI composite from four preceding accepted observations. The forecast horizon is seven days between composite start dates, rather than between individual satellite acquisition dates.

The five input features, in order, are:

1. `ndvi_mean`
2. `ndre_mean`
3. `si_mean`
4. `days_since_season_start`
5. `days_since_previous_observation`

Season start is a calendar reference (1 October), not a verified sowing date. The first observation in each input window has its preceding-gap feature set to zero. Irregular observation intervals are retained and represented by the temporal features. Input standardization is fitted on training windows only; targets remain in original NDVI units.

| Split | Assigned seasons | Sequences | Input shape |
| --- | --- | ---: | --- |
| Training | 2016–17 to 2021–22 | 52 | `(52, 4, 5)` |
| Validation | 2022–23 and 2023–24 | 29 | `(29, 4, 5)` |
| Test | 2024–25 and 2025–26 | 27 | `(27, 4, 5)` |
| Total | 10 assigned seasons | 108 | — |

The 2016–17 season yields no eligible seven-day forecasting sequences, so five seasons contribute to training. The windows overlap within seasons and are not independent field experiments. No season appears in more than one split.

### LSTM architecture and training

The existing configurable `YieldLSTM` class is reused for NDVI forecasting without changing its original default architecture. The current experiment uses the following configuration:

| Setting | Value |
| --- | --- |
| Input observations / features | 4 / 5 |
| LSTM hidden size / layers | 16 / 1 |
| Output | One NDVI prediction per sequence |
| Trainable parameters | 1,489 |
| Batch size | 8 |
| Optimizer / learning rate | Adam / 0.001 |
| Loss function | Mean squared error (MSE) |
| Maximum epochs / early-stopping patience | 200 / 20 |
| Random seed / device | 42 / CPU |

The final LSTM time-step representation is passed to a linear regression layer. The best checkpoint is selected by validation MSE; the test split is excluded from training and checkpoint selection. Training ran for 128 epochs, with the best checkpoint at epoch 108.

## Experimental results

Three forecasting methods are evaluated on the same sequences: persistence (last observed NDVI), ridge regression (flattened input windows, alpha = 1.0, fitted on training data only), and the trained LSTM.

### Validation (29 sequences)

| Model | MAE | RMSE | R² | Mean bias |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 0.012880 | 0.017951 | 0.644899 | +0.006836 |
| Ridge regression | 0.011523 | 0.015651 | 0.730069 | +0.005116 |
| LSTM | **0.010869** | **0.014685** | **0.762360** | **+0.003012** |

### Temporal holdout test (27 sequences)

| Model | MAE | RMSE | R² | Mean bias |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 0.011212 | 0.015809 | 0.595797 | **+0.004316** |
| Ridge regression | **0.010586** | 0.014624 | 0.654120 | −0.006338 |
| LSTM | 0.010862 | **0.013634** | **0.699343** | −0.008341 |

The LSTM achieves the lowest test RMSE, approximately 13.75% below persistence and 6.77% below ridge regression. Ridge regression has a slightly lower test MAE, while persistence has the smallest absolute mean bias. Mean bias is defined as prediction minus observation. The LSTM underestimates NDVI on average in both test seasons.

The test results are preliminary temporal holdout results for one field. The later seasons were previously inspected during exploratory satellite analysis; they are not a completely untouched external validation dataset. The results do not establish statistically significant superiority over ridge regression or generalization to other farms. **These metrics describe NDVI forecasting, not measured crop yield prediction accuracy.**

### WOFOST integration and diagnostics

WOFOST 7.2 potential-production (`Wofost72_PP`) and water-limited (`Wofost72_WLP_CWB`) simulations were compared with the same `Winter_wheat_107` cultivar, weather, soil and management configuration for the 2025–26 simulation season.

| Simulated parameter | Potential production | Water-limited production |
| --- | ---: | ---: |
| Maximum leaf area index (LAI) | 7.0852 | 6.8934 |
| Anthesis proxy (DVS ≥ 1) | 2 April 2026 | 2 April 2026 |
| Maturity (DVS ≥ 2) | 5 May 2026 | 5 May 2026 |
| Final above-ground dry biomass (TAGP, kg/ha) | 9,048.45 | 5,542.74 |
| Final storage-organ dry biomass (TWSO, kg/ha) | 1,025.91 | 1.63 |
| Harvest index (TWSO / TAGP) | 0.11338 | 0.000295 |

Both simulations produce low storage-organ biomass and require regional calibration. Diagnostics identify water limitation and insufficient gross assimilation relative to potential maintenance respiration as contributors to premature grain accumulation failure. In potential production, available assimilates become zero from 11 April through the remaining recorded grain-filling rate calculations.

The 16 matched weekly satellite composites and corresponding mean WOFOST states show negative NDVI–LAI correlation (Pearson r = −0.8163). This preliminary comparison uses composite intervals rather than exact contributing acquisition dates and does not establish the cause of the disagreement. Satellite observations and simulated wheat states are therefore not treated as interchangeable training labels.

See [WOFOST documentation](../wofost/README.md) for the crop simulation module and additional experiments.

## Repository structure

The following is an overview of the main files; historical experiments and other existing WOFOST inputs and outputs are retained.

```text
VHR-YieldNet/
├── README.md
├── .gitignore
├── s2_vegetation_indices_timeseries.csv       # Original observations
├── s2_field_vegetation_indices_timeseries.csv # Corrected observations
├── lstm/
│   ├── lstm_model.py                         # Configurable LSTM architecture
│   ├── extract_field_timeseries.py            # Field polygon extraction
│   ├── prepare_growth_sequences.py            # Supervised temporal dataset
│   ├── train_growth_lstm.py                   # Training and early stopping
│   ├── evaluate_growth_lstm.py                # Comparative evaluation
│   ├── prepare_sequences.py                   # Existing WOFOST sequences
│   ├── prepare_satellite_sequences.py         # Legacy satellite sequences
│   ├── growth_sequences_metadata.csv          # Sequence traceability
│   └── outputs/
│       └── growth_lstm_training_history.csv
└── wofost/
    ├── README.md
    ├── run_wheat_test.py
    ├── compare_production_modes.py
    ├── diagnose_production_modes.py
    ├── agromanagement/
    ├── field/
    ├── soil/
    ├── weather/
    ├── wofost_site/
    └── outputs/
        └── production_mode_comparison.csv
```

## Running the current pipeline

Run the following commands from the repository root. Python with PyTorch, NumPy and pandas is required for LSTM development; PCSE is required for WOFOST, and tifffile for the raw satellite extraction. A pinned dependency environment and clean-machine reproduction have not yet been established. Use the existing working project environment where possible.

### 1. Regenerate the field-level observations (optional)

The corrected CSV is intended to be version-controlled, so the raw extraction step is not needed for training from that CSV. To regenerate it, obtain the team's original satellite export archive and place `vhr_yieldnet_weekly-20261103T161614Z-1-001.zip` in the repository root. The archive is a local input excluded by `.gitignore`.

```cmd
python lstm\extract_field_timeseries.py
```

### 2. Prepare the supervised dataset

```cmd
python lstm\prepare_growth_sequences.py
```

This creates `lstm/growth_sequences.pt` and updates `lstm/growth_sequences_metadata.csv`.

### 3. Train the LSTM

```cmd
python lstm\train_growth_lstm.py
```

This generates `lstm/outputs/growth_lstm_best.pt` and `lstm/outputs/growth_lstm_training_history.csv`.

### 4. Evaluate the model and baselines

```cmd
python lstm\evaluate_growth_lstm.py --split validation
python lstm\evaluate_growth_lstm.py --split test
```

The evaluator checks checkpoint compatibility, reports overall and season-wise metrics, and prints results to the terminal without creating additional evaluation files. Use validation for model selection; reserve test evaluation for a frozen configuration.

### 5. Run WOFOST production-mode experiments

```cmd
python wofost\compare_production_modes.py
python wofost\diagnose_production_modes.py
```

The scripts generate the production-mode summary and detailed daily simulation and physiological diagnostic CSVs under `wofost/outputs/`.

## Reproducibility and repository policy

- Retain reusable source code, corrected observations, sequence metadata, training history and the production-mode summary in Git, subject to the team's data-sharing policy.
- Keep raw satellite archives, original soil rasters, generated sequence tensors, trained checkpoints and new detailed production-mode diagnostics locally; these are excluded by `.gitignore`.
- Regenerate ignored LSTM artifacts using the commands above. Existing tracked historical outputs are preserved.
- All six new Python scripts have passed local syntax validation and have been executed successfully. Dataset checks, forward/backward propagation, checkpoint restoration and validation/test evaluation have passed locally.
- Clean-environment reproduction, a pinned dependency specification and independent external validation remain outstanding.

## Limitations and next steps

- Confirm the field's actual crop identity, sowing and harvest dates, cultivar and irrigation management.
- Obtain validated 2.5 m super-resolved vegetation inputs with appropriate spectral-band support and quality controls. The current experiment uses native-resolution exports.
- Expand to additional field-seasons and obtain measured crop growth and yield labels for independent validation.
- Calibrate WOFOST with representative regional cultivar, soil, weather and management evidence; the current soil configuration is based on representative SoilGrids information, not field laboratory measurements.
- Establish a scientifically justified relationship between satellite vegetation indices and simulated crop states before implementing physics-informed fusion. Do not force the LSTM to reproduce the current mismatched WOFOST trajectory.
- Preserve the current trained LSTM as an exploratory benchmark; evaluate future changes on new data rather than tuning on the reported test seasons.

The current implementation is a research baseline for the ongoing LSTM growth-trajectory development stage. Physics-informed joint training, validated wheat yield prediction and explainability are subsequent project objectives.



## Verified Development Environment

The current exploratory LSTM and WOFOST workflows were
successfully executed using the following local development
environment on 24 November 2026.

| Dependency | Tested Version |
|---|---|
| Python (Windows, 64-bit) | 3.12.10 |
| PyTorch | 2.14.1 |
| NumPy | 2.5.1 |
| Pandas | 3.0.3 |
| PCSE | 6.0.13 |
| Tifffile | 2026.11.16 |
| Matplotlib | 3.11.0 |

LSTM training was performed on CPU using a fixed random
seed of 42 and deterministic PyTorch operations.

The WOFOST diagnostic scripts access version-sensitive
PCSE internal interfaces. Compatibility with other PCSE
versions has not yet been established.

These versions describe the tested local environment,
rather than a complete dependency lockfile for the
entire team project.







---

## Weekly Development Update - 3 December 2026

**Reporting week:** 30 November - 6 December 2026

**Contributor:** Pratik

**Assigned development phase:** LSTM Growth Trajectory Training
(2 November - 13 December 2026)

### 1. Development objective

This week's development focused on making the existing LSTM
growth forecasting pipeline configurable, reproducible and
compatible with alternative vegetation-index datasets.

The original native-resolution baseline, model architecture,
season-wise dataset splits and WOFOST simulation results were
preserved.

The updated pipeline prepares the temporal learning module
for future validated 2.5 m super-resolution inputs without
modifying the team's upstream super-resolution implementation.

### 2. Modified source files

| File | Improvements |
|---|---|
| `prepare_growth_sequences.py` | Configurable inputs, source provenance validation, isolated outputs and feature profiles |
| `train_growth_lstm.py` | Configurable sequence inputs, isolated training outputs and dataset fingerprint recording |
| `evaluate_growth_lstm.py` | Configurable evaluation inputs, fingerprint verification and extended compatibility checks |

No changes were made to the LSTM architecture, field extraction
algorithm, WOFOST simulation parameters or other team members'
implementation.

### 3. Input provenance and quality validation

The sequence preparation pipeline now requires the following
provenance columns:

- `source_file`
- `source_type`
- `crop_identity`

The loader rejects missing provenance information, unexpected
declared satellite sources and mixed source types.

The existing minimum valid field-pixel coverage threshold
of 80% is retained.

The original dataset contains 178 accepted observations across
10 assigned seasons.

The current source remains:

`Sentinel-2 nominal 10m export`

The crop identity remains:

`unverified`

These checks establish consistency of declared metadata.
They do not independently verify spatial resolution, spectral
accuracy, crop identity or super-resolution quality.

### 4. Configurable vegetation feature profiles

Two feature profiles are now supported.

| Feature | Full profile | NDVI-only profile |
|---|---|---|
| NDVI | Included | Included |
| NDRE | Included | Excluded |
| SI | Included | Excluded |
| Days since season start | Included | Included |
| Days since previous observation | Included | Included |
| Total input features | 5 | 3 |

The full profile preserves the original model configuration.

The NDVI-only profile allows experiments using vegetation
observations that do not provide NDRE or SI.

This is particularly useful for future RGB+NIR super-resolution
inputs, subject to independent data-quality verification.

Missing vegetation indices are not fabricated or replaced with
artificial values.

The existing LSTM training script derives its input dimension
from the selected feature columns.

### 5. Dataset compatibility and reproducibility

Both feature profiles were tested using the original
nominal-resolution observations.

| Dataset split | Full profile shape | NDVI-only shape |
|---|---|---|
| Training | `(52, 4, 5)` | `(52, 4, 3)` |
| Validation | `(29, 4, 5)` | `(29, 4, 3)` |
| Test | `(27, 4, 5)` | `(27, 4, 3)` |

Both profiles contain 108 sequences and retain the seven-day
NDVI forecasting horizon.

The following properties were verified:

- Original five-feature tensors reproduced exactly.
- Prediction targets remained identical.
- Retained normalized features agreed within numerical tolerance.
- Normalization remained fitted on training inputs only.
- Original sequence metadata remained unchanged.
- Existing baseline model and training history were preserved.

The NDVI-only compatibility experiment used a temporary CSV
containing NDVI and the required observation metadata, without
NDRE or SI columns.

This experiment did not use actual super-resolved satellite data.

### 6. Experimental output isolation

The updated sequence preparation and training scripts support
separate experimental output directories.

Custom datasets and alternative feature profiles require a
separate output directory.

Existing experimental output directories are rejected to
prevent accidental overwriting.

Running the scripts without custom arguments retains the
original baseline behavior and can regenerate or overwrite
the default outputs. Separate output directories should
therefore be used for new experiments.

Temporary external directories were used during verification,
and the generated experimental files were removed after testing.

SHA-256 checks confirmed that the original baseline tensors,
metadata, checkpoint and training history remained unchanged
during the isolated end-to-end experiment.

### 7. Dataset fingerprint and checkpoint provenance

New training checkpoints record:

- Input sequence tensor path.
- Original observation source path.
- Declared satellite source type.
- SHA-256 fingerprint of the sequence tensor.
- Feature columns and normalization statistics.
- Training configuration and random seed.
- Best validation epoch and performance.

The evaluator verifies the dataset fingerprint and compares
the dataset and checkpoint configurations.

The following invalid cases were successfully rejected:

- Custom evaluation without an explicit checkpoint.
- Custom checkpoint without a dataset fingerprint.
- Checkpoint containing an incorrect dataset fingerprint.

The original legacy checkpoint remains supported through
the default evaluation paths. Its original fingerprint
is unavailable because it predates this implementation.

The fingerprint verifies the sequence tensor's identity,
not the scientific validity of the underlying satellite data
or the integrity of every external metadata field.

### 8. Updated experimental commands

Run all commands from the repository root.

#### Prepare an isolated full-feature experiment

```cmd
python -B lstm\prepare_growth_sequences.py --feature-profile full --output-dir lstm\experiments\full_sequences
```

#### Prepare an isolated NDVI-only experiment

```cmd
python -B lstm\prepare_growth_sequences.py --feature-profile ndvi-only --output-dir lstm\experiments\ndvi_sequences
```

#### Train the NDVI-only LSTM

```cmd
python -B lstm\train_growth_lstm.py --data lstm\experiments\ndvi_sequences\growth_sequences.pt --output-dir lstm\experiments\ndvi_training
```

#### Evaluate the NDVI-only LSTM

```cmd
python -B lstm\evaluate_growth_lstm.py --split validation --data lstm\experiments\ndvi_sequences\growth_sequences.pt --checkpoint lstm\experiments\ndvi_training\growth_lstm_best.pt
```

The evaluator automatically locates the sequence metadata CSV
beside the input tensor unless `--metadata` is explicitly supplied.

#### Evaluate the original baseline

```cmd
python -B lstm\evaluate_growth_lstm.py --split validation
```

The example experiment directories must not already exist.
Choose a new directory for each additional experiment.

These example commands create local experimental outputs.
Generated experiment files should not be committed
without reviewing the repository's data-sharing policy.

### 9. Deterministic baseline training verification

The original five-feature LSTM was reproduced using the
updated configurable pipeline.

| Training parameter | Reproduced result |
|---|---:|
| Training samples | 52 |
| Validation samples | 29 |
| Trainable parameters | 1489 |
| Random seed | 42 |
| Best epoch | 108 |
| Early stopping epoch | 128 |
| Best validation MSE | 0.00021565 |
| Validation RMSE | 0.01468502 |
| Validation MAE | 0.01086938 |
| Validation R2 | 0.76235988 |

The following results matched the original experiment exactly:

- Sequence tensors.
- Normalization statistics.
- Model state tensors.
- Complete training history.
- Reported validation evaluation results.

The updated sequence preparation, training and evaluation
scripts successfully completed an isolated end-to-end run.

### 10. NDVI-only LSTM experiment

A separate three-feature model was trained and evaluated
using the same native-resolution observations and season splits.

The original training hyperparameters were retained.

| Metric | Full LSTM | NDVI-only LSTM |
|---|---:|---:|
| Input features | 5 | 3 |
| Trainable parameters | 1489 | 1361 |
| Best epoch | 108 | 69 |
| Epochs executed | 128 | 89 |
| Validation MAE | 0.01086938 | 0.01163535 |
| Validation MSE | 0.00021565 | 0.00021789 |
| Validation RMSE | 0.01468502 | 0.01476126 |
| Validation R2 | 0.76235988 | 0.75988603 |
| Mean prediction bias | 0.00301173 | 0.00268831 |

The NDVI-only experiment achieved approximately:

- 40% fewer input features.
- 8.60% fewer trainable parameters.
- 30.47% fewer executed training epochs.
- 0.52% higher validation RMSE.
- 7.05% higher validation MAE.

The three-feature LSTM retained similar overall validation
RMSE while removing the NDRE and SI input requirements.

#### NDVI-only benchmark comparison

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Persistence | 0.01287964 | 0.01795108 | 0.64489909 |
| Ridge regression | 0.01170865 | 0.01572280 | 0.72758519 |
| LSTM | 0.01163535 | 0.01476126 | 0.75988603 |

The NDVI-only LSTM achieved the lowest overall validation
RMSE among these three forecasting methods.

#### Season-wise LSTM RMSE

| Validation season | Full LSTM | NDVI-only LSTM |
|---|---:|---:|
| 2022-2023 | 0.013168 | 0.011500 |
| 2023-2024 | 0.016360 | 0.017981 |

The reduced-feature model performed better in the first
validation season but worse in the second.

The original full-feature model remains the primary
native-resolution benchmark. The NDVI-only configuration
is retained as an alternative for future spectrally
compatible datasets.

These results are based on one field, two validation
seasons and one random seed. They do not establish
statistical equivalence or generalization to other farms.

The test split was not evaluated for the new feature-profile
experiment or used for its checkpoint selection.

The temporary NDVI-only checkpoint and experimental
training outputs were removed after verification.
The model can be regenerated using the commands above.

### 11. Seasonal vegetation trajectory analysis

Training and validation observations were grouped into
three calendar periods:

- Early: October-November.
- Middle: December-January.
- Late: February-March.

These periods are calendar-based analytical groups,
not confirmed biological crop-growth stages.

| Period | Training mean NDVI | Validation mean NDVI |
|---|---:|---:|
| Early | 0.213998 | 0.213949 |
| Middle | 0.161612 | 0.156032 |
| Late | 0.133020 | 0.117089 |

The mean observed NDVI declined by approximately 37.84%
from early to late periods in training observations and
45.27% in validation observations.

All eight examined training and validation seasons had
their highest available NDVI observation during October
or November.

The highest observed NDVI was 0.281756 on 12 November 2021.

These are maxima among available observations rather
than independently verified seasonal vegetation peaks.

#### Forecast target distribution

| Calendar period | Training sequences | Validation sequences |
|---|---:|---:|
| Early | 5 | 4 |
| Middle | 21 | 14 |
| Late | 26 | 11 |
| Total | 52 | 29 |

Early-season targets account for only 9.62% of training
sequences and 13.79% of validation sequences.

This limited early-season representation should be
considered when interpreting forecasting performance.

No artificial observations were introduced and the
established season-wise dataset splits were preserved.

### 12. WOFOST temporal alignment assessment

A read-only temporal alignment audit was conducted
for the existing 2025-2026 WOFOST wheat simulation.

| Alignment parameter | Result |
|---|---|
| Satellite observation start | 15 October 2025 |
| Satellite observation end | 25 March 2026 |
| WOFOST simulation start | 15 November 2025 |
| WOFOST simulation end | 5 May 2026 |
| Accepted satellite observations | 21 |
| WOFOST daily records | 172 |
| Exact date matches | 16 |
| Observations before simulation | 5 |
| Observations after simulation | 0 |
| Temporal matching rate | 76.19% |

The maximum LAI among matched dates was 6.694818
on 25 February 2026.

The final matched observation on 25 March 2026
corresponded to:

| Simulated variable | Value |
|---|---:|
| DVS | 0.866243 |
| LAI | 4.171939 |
| TAGP (kg/ha) | 5541.112632 |

The available satellite observations end before simulated
anthesis and do not cover the subsequent simulated grain
development period.

Exact matching uses weekly composite reference dates,
not necessarily the individual acquisition dates
contributing to each satellite composite.

The temporal alignment audit demonstrates technical
date-matching feasibility but does not establish
biological agreement between satellite NDVI and
simulated wheat growth.

The earlier negative NDVI-LAI correlation and the
unverified crop identity remain unresolved limitations.

No WOFOST parameters were modified, and no physics-informed
joint training was performed.

### 13. Verification summary

| Verification | Result |
|---|---|
| Valid observation loading | PASS |
| Invalid source rejection | PASS |
| Mixed source rejection | PASS |
| Missing provenance rejection | PASS |
| Sequence command-line interface | PASS |
| Sequence output protection | PASS |
| Baseline sequence reproducibility | PASS |
| Training command-line interface | PASS |
| Training output protection | PASS |
| Deterministic training reproducibility | PASS |
| Evaluation command-line interface | PASS |
| Incorrect fingerprint rejection | PASS |
| Legacy checkpoint compatibility | PASS |
| Full end-to-end baseline pipeline | PASS |
| Full feature profile compatibility | PASS |
| NDVI-only sequence compatibility | PASS |
| NDVI-only end-to-end pipeline | PASS |
| Seasonal calendar coverage analysis | Completed |
| WOFOST temporal alignment audit | Completed |
| Original baseline file integrity | PASS |

These checks were completed in the existing local
development environment. Independent clean-environment
reproduction remains outstanding.

### 14. Current development status

| Component | Status |
|---|---|
| Configurable LSTM sequence preparation | Implemented and verified |
| Configurable LSTM training | Implemented and verified |
| Configurable LSTM evaluation | Implemented and verified |
| Experimental output isolation | Implemented and verified |
| Dataset fingerprint verification | Implemented and verified |
| Full vegetation feature profile | Verified |
| NDVI-only feature profile | Verified |
| Native-resolution baseline reproducibility | Verified |
| Super-resolution input interface readiness | Prepared and tested with native-resolution inputs |
| Actual validated 2.5 m LSTM training | Pending upstream data |
| Biological crop-stage validation | Pending |
| Measured crop yield validation | Pending |
| Physics-informed joint training | Subsequent development phase |

### 15. Outstanding dependencies and next steps

Before validated super-resolution growth-trajectory
training and physics-informed fusion can proceed:

1. Obtain validated 2.5 m super-resolution vegetation
   observations from the upstream satellite pipeline.

2. Verify spectral compatibility, field boundaries,
   temporal correspondence and observation quality.

3. Confirm crop identity and actual sowing, harvest
   and management information.

4. Obtain measured crop-growth and yield observations.

5. Resolve the disagreement between observed vegetation
   trajectories and simulated WOFOST wheat growth.

6. Establish a scientifically justified physical
   relationship before introducing physics-informed losses.

7. Preserve the original exploratory model and evaluate
   subsequent models using additional independent data.

The completed work establishes a configurable and
reproducible NDVI forecasting pipeline.

It does not yet establish validated super-resolution
crop-growth prediction, measured farm yield accuracy
or completed WOFOST-LSTM physics-informed fusion.



---

## Week 23: Physics-Informed Loss and Joint Model Development

**Duration:** 14–20 December 2026
**Contributor:** Pratik
**Sprint:** PINN Loss and Joint Model Training

### 1. Work Completed

- Synchronized the personal branch with upstream main
  at commit `8194237`.
- Verified existing WOFOST physical trajectories.
- Implemented structural physics-informed loss.
- Developed temporal alignment between satellite
  sequences and WOFOST observations.
- Implemented a dual-branch LSTM-WOFOST fusion model.
- Integrated empirical, physical target and physics losses.
- Verified gradient propagation and model optimization.
- Conducted controlled training and physics-loss ablation.
- Implemented kg/pixel conversion and verified a
  synthetic GeoTIFF for downstream integration.

### 2. New Source Files

| File | Purpose |
|---|---|
| `physics_loss.py` | Physical consistency constraints |
| `fusion_alignment.py` | Temporal alignment and validity masks |
| `fusion_model.py` | Dual-branch LSTM-WOFOST architecture |
| `fusion_loss.py` | Combined training objective |
| `yield_export.py` | Yield conversion from kg/ha to kg/pixel |

### 3. Physics-Informed Architecture

The fusion model processes satellite observations
and WOFOST physical states through separate LSTM
encoders before combining their representations.

Physical variables: LAI, TAGP, TWLV, TWST and TWSO.

Implemented constraints:

- Nonnegative LAI and biomass.
- Biomass balance: TAGP = TWLV + TWST + TWSO.
- Storage consistency: TWSO <= TAGP.

Combined training objective:

    L_total = L_NDVI + alpha * L_physical
              + lambda * L_physics

The architecture supports missing physical inputs
and configurable loss weights.

| Configuration | Trainable parameters |
|---|---:|
| NDVI-only satellite features | 3,526 |
| Full satellite features | 3,654 |

### 4. Temporal Alignment Results

| Partition | Total sequences | Complete physical matches |
|---|---:|---:|
| Training | 52 | 0 |
| Validation | 29 | 0 |
| Testing | 27 | 9 |
| Total | 108 | 9 |

All alignment integrity tests passed.

Available WOFOST trajectories cover only the
held-out 2025-2026 season. No test-season observations
were used for model optimization.

### 5. Controlled Training Results

Configuration: 200 epochs, Adam optimizer,
learning rate 0.001, seed 42 and four synthetic
samples with three valid physical targets.

| Metric | Initial | Final |
|---|---:|---:|
| Combined loss | 7.333636 | 0.030614 |
| NDVI loss | 0.070064 | 0.002631 |
| Physical target loss | 7.108425 | 0.027663 |
| Physics loss | 0.155148 | 0.000320 |

Combined training loss decreased by 99.58%.

All model architecture, numerical loss, masking,
gradient propagation and optimization tests passed.

### 6. Physics-Loss Ablation

| Metric | Without physics | With physics |
|---|---:|---:|
| NDVI loss | 0.001742 | 0.002631 |
| Physical target loss | 0.011651 | 0.027663 |
| Physics loss | 0.011136 | 0.000320 |
| Biomass balance error (kg/ha) | 92.9397 | 16.4620 |

Physics regularization reduced biomass balance error
by 82.29% and physics consistency loss by 97.12%,
while increasing empirical and physical target errors.

These synthetic experiments demonstrate technical
feasibility, not real-world prediction accuracy.

### 7. Yield Conversion and Integration

Output convention:

    kg/pixel = kg/ha * pixel_area_m2 / 10000

A synthetic GeoTIFF was generated and verified
for downstream integration.

| Property | Value |
|---|---|
| CRS | EPSG:32643 |
| Resolution | 2.5 m x 2.5 m |
| Data type | Float32 |
| Bands | 1 |
| Unit | kg_per_pixel |
| NoData | -9999 |
| IS_MOCK | true |
| Expected synthetic total | 9.375 kg |

All conversion and 11 invalid-input tests passed.
GeoTIFF values and metadata were verified.

The sample is not an actual yield prediction.
Unit conversion preserves the original dry or wet
mass basis. Downstream integration testing is pending.

### 8. Current Limitations

- Validated 2.5 m SR training imagery unavailable.
- Missing verified crop identity and measured yield.
- Missing training and validation WOFOST trajectories.
- Local Pandas and PCSE import restrictions.
- No independent real-data joint model evaluation.

### 9. Next Steps

- Obtain validated SR vegetation sequences.
- Generate season-specific WOFOST trajectories.
- Construct leakage-safe paired training datasets.
- Train and validate the joint model on eligible data.
- Optimize physics-loss weights.
- Develop validated field-level yield raster outputs.

### 10. Weekly Conclusion

Established the preliminary physics-informed
LSTM-WOFOST fusion framework and verified its
optimization and structural consistency.

Existing benchmarks, checkpoints and other
contributors' source code remain unchanged.

Actual supervised yield training remains pending
suitable upstream data and environment availability.
