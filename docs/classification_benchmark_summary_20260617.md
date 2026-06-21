# Classification benchmark summary 2026-06-17

## Scope

This benchmark compares three classification models on three training pools:

- `pointnet_cls`
- `pointnet2_cls_ssg`
- `pointnet2_cls_msg`

Training pools:

- `Real-only`: real labelled 7D laserlines only
- `Syn-only`: synthetic labelled 7D laserlines only
- `Real+Syn`: real plus synthetic labelled 7D laserlines

The synthetic high-noise folder was excluded from `Syn-only` and `Real+Syn`:

```text
\\sz-fileserver\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA\Syn_Data\Labelled_7D\syn_11k_5perspective_high_noice
```

## Data And Preprocessing

Source format:

```text
x, y, z, nx, ny, nz, label
```

Audit result:

| Source | Files | Points | Format result |
|---|---:|---:|---|
| Real labelled 7D | 38,322 | 50,328,100 | all valid `N x 7`, `y=0`, `ny=0`, labels `{0,1}` |
| Synthetic labelled 7D | 73,182 | 147,209,736 | all valid `N x 7`, `y=0`, `ny=0`, labels `{0,1}` |

Classification preprocessing uses only raw `x,y,z` from disk and then:

1. forces `y=0`,
2. resamples to `num_point=2048`,
3. normalizes XYZ to unit radius,
4. applies train-time augmentation,
5. recomputes normals on the normalized line,
6. feeds `xyz+normals` to the models.

## Configs

| Training pool | Config |
|---|---|
| Real+Syn | `configs/classification_z_all_real_syn.yaml` |
| Real-only | `configs/classification_z_real_only.yaml` |
| Syn-only | `configs/classification_z_syn_only.yaml` |

Run wrapper:

```powershell
.\scripts\run_z_classification_benchmarks.ps1
```

Local data sync helper:

```powershell
.\scripts\sync_0_data_to_local.ps1 -DestinationDataRoot "D:\laserline_0_DATA"
```

## Train And Validation Splits

No independent test set was reserved during training. The benchmark used grouped train/validation splits. Final independent checks below are separate post-training evaluations on AOV / IO / cross-domain datasets.

| Training pool | Train | Validation | Test during benchmark |
|---|---:|---:|---:|
| Real+Syn | 60,728 | 28,111 | 0 |
| Real-only | 28,380 | 9,942 | 0 |
| Syn-only | 40,407 | 10,110 | 0 |

## Train, Validation, AOV Test

AOV test dataset:

```text
\\sz-fileserver\18_MT_Gruppe_Robotik\HiWi\Moritz Musch\00_Projekte\SenRob 2.0\Grat schleifen AOV DOE erweitert\25mms_27,5N
```

Ground truth assumption:

- `vorher.npy`: 799 lines, expected `mit_grat`
- `nachher.npy`: 800 lines, expected `ohne_grat`

| Training | Model | Best epoch | Train acc | Val acc | AOV acc | AOV F1 | vorher correct | nachher correct |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Real+Syn | pointnet | 31 | 99.75% | 94.40% | 87.74% | 87.73% | 731/799 = 91.49% | 672/800 = 84.00% |
| Real+Syn | pointnet2 SSG | 34 | 99.95% | 96.74% | 80.11% | 79.69% | 756/799 = 94.62% | 525/800 = 65.62% |
| Real+Syn | pointnet2 MSG | 20 | 99.91% | 98.86% | 69.29% | 66.68% | 778/799 = 97.37% | 330/800 = 41.25% |
| Real-only | pointnet | 11 | 99.46% | 99.44% | 50.03% | 33.35% | 0/799 = 0.00% | 800/800 = 100.00% |
| Real-only | pointnet2 SSG | 9 | 99.65% | 99.84% | **95.00%** | **94.99%** | 728/799 = 91.11% | 791/800 = 98.88% |
| Real-only | pointnet2 MSG | 5 | 99.58% | 99.24% | 77.80% | 77.05% | 766/799 = 95.87% | 478/800 = 59.75% |
| Syn-only | pointnet | 13 | 99.43% | 100.00% | 73.05% | 70.92% | 368/799 = 46.06% | 800/800 = 100.00% |
| Syn-only | pointnet2 SSG | 6 | 99.82% | 100.00% | 86.05% | 86.02% | 647/799 = 80.98% | 729/800 = 91.12% |
| Syn-only | pointnet2 MSG | 1 | 98.32% | 99.98% | 90.18% | 90.17% | 747/799 = 93.49% | 695/800 = 86.88% |

Best AOV result:

```text
Real-only + pointnet2_cls_ssg
```

It is the most balanced model on `25mms_27,5N`:

- overall AOV accuracy: `95.00%`
- AOV macro F1: `94.99%`
- `vorher` as `mit_grat`: `91.11%`
- `nachher` as `ohne_grat`: `98.88%`

## Cross-Domain Checks

These tests measure domain transfer. They were not part of training.

| Direction | pointnet acc | pointnet2 SSG acc | pointnet2 MSG acc |
|---|---:|---:|---:|
| Real-only -> Synthetic | 53.29% | 50.19% | **71.34%** |
| Syn-only -> Real | **76.79%** | 54.74% | 59.49% |

Cross-domain conclusion: the domain gap is substantial. High validation accuracy within one pool does not guarantee transfer to the other domain.

## IO Ohne-Grat Check

Dataset:

```text
C:\Users\marco.schneider\Desktop\KI_Parameter\REPO\data\IO\blaues_vlies_IO.npy
```

Assumption: all 799 extracted lines are `ohne_grat`.

Real+Syn models all predicted `ohne_grat` for every line:

| Model | Correct `ohne_grat` | False `mit_grat` |
|---|---:|---:|
| pointnet | 799/799 | 0 |
| pointnet2 SSG | 799/799 | 0 |
| pointnet2 MSG | 799/799 | 0 |

## Run Artifacts

Benchmark root:

```text
log/classification/benchmarks/
```

Training runs:

- `z_all_real_syn_20260617_170122`
- `z_real_only_20260617_170122`
- `z_syn_only_20260617_170122`

Per model artifacts:

- `resolved_config.yaml`
- `train_val_split_manifest.json`
- `history.csv`
- `best_metrics.json`
- `checkpoints/best_model.pth`
- `logs/<model>.txt`

Post-training evaluations were saved next to the model runs as named metric files, for example:

- `aov_25mms_275n_test_metrics.json`
- `aov_25mms_275n_confusion_matrix.csv`
- `io_ohne_grat_test_metrics.json`
- `real_on_syn_test_metrics.json`
- `syn_on_real_test_metrics.json`
