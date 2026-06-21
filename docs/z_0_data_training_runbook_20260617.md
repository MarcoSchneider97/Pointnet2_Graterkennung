# Z 0_DATA classification training runbook

This setup trains the three requested classification models:

- `pointnet_cls`
- `pointnet2_cls_ssg`
- `pointnet2_cls_msg`

Benchmark results and interpretation are summarized in `docs/classification_benchmark_summary_20260617.md`.

The configs read labelled 7D numpy files directly from:

- `\\sz-fileserver\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA\Real_Data\Labelled_7D`
- `\\sz-fileserver\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA\Syn_Data\Labelled_7D`

The synthetic high-noise folder is excluded in the `all` and `syn_only` configs:

`\\sz-fileserver\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA\Syn_Data\Labelled_7D\syn_11k_5perspective_high_noice`

## Preflight

Run this before long training jobs. It checks discovery, train/val split, preprocessing normalization, feature shape, normal lengths, and a forward pass through all configured models.

```powershell
cd "C:\Users\marco.schneider\Documents\KI_Graterkennung (NEU)\REPO"

& "C:\Users\marco.schneider\.conda\envs\SenRob\python.exe" data_utils\preflight_classification_training.py `
  --config configs\classification_z_all_real_syn.yaml
```

Repeat for:

```powershell
& "C:\Users\marco.schneider\.conda\envs\SenRob\python.exe" data_utils\preflight_classification_training.py `
  --config configs\classification_z_real_only.yaml

& "C:\Users\marco.schneider\.conda\envs\SenRob\python.exe" data_utils\preflight_classification_training.py `
  --config configs\classification_z_syn_only.yaml
```

## Training

For fastest training, sync the labelled data to a local SSD first. This avoids slow per-epoch reads of many small `.npy` files over SMB/UNC:

```powershell
.\scripts\sync_0_data_to_local.ps1 -DestinationDataRoot "D:\laserline_0_DATA"
```

Then run all benchmarks from the local copy:

```powershell
.\scripts\run_z_classification_benchmarks.ps1 -DataRoot "D:\laserline_0_DATA"
```

Preferred: run all three benchmark jobs sequentially with artifact validation:

```powershell
.\scripts\run_z_classification_benchmarks.ps1
```

If `Z:` is not mapped in the current PowerShell session, pass the accessible UNC/base folder instead:

```powershell
.\scripts\run_z_classification_benchmarks.ps1 `
  -DataRoot "\\SERVER\SHARE\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA"
```

You can also pass the roots individually:

```powershell
.\scripts\run_z_classification_benchmarks.ps1 `
  -RealRoot "\\SERVER\SHARE\...\0_DATA\Real_Data\Labelled_7D" `
  -SynRoot "\\SERVER\SHARE\...\0_DATA\Syn_Data\Labelled_7D" `
  -ExcludedSynRoot "\\SERVER\SHARE\...\0_DATA\Syn_Data\Labelled_7D\syn_11k_5perspective_high_noice"
```

This runs:

1. Real + synthetic
2. Real only
3. Synthetic only

For a quick dry run of only the preflight checks:

```powershell
.\scripts\run_z_classification_benchmarks.ps1 -PreflightOnly -PreflightSampleChecks 4
```

Real + synthetic:

```powershell
& "C:\Users\marco.schneider\.conda\envs\SenRob\python.exe" benchmark_classification_models.py `
  --config configs\classification_z_all_real_syn.yaml `
  --benchmark_name z_all_real_syn_20260617
```

Real only:

```powershell
& "C:\Users\marco.schneider\.conda\envs\SenRob\python.exe" benchmark_classification_models.py `
  --config configs\classification_z_real_only.yaml `
  --benchmark_name z_real_only_20260617
```

Synthetic only:

```powershell
& "C:\Users\marco.schneider\.conda\envs\SenRob\python.exe" benchmark_classification_models.py `
  --config configs\classification_z_syn_only.yaml `
  --benchmark_name z_syn_only_20260617
```

The benchmark configs set `classification.benchmark.skip_test: true` because no independent holdout root was specified. Training still uses the configured trace-grouped train/validation split and writes best validation metrics per model.

## Preprocessing behavior

For 7D files (`x,y,z,nx,ny,nz,label`), the classification loader intentionally uses only raw `x,y,z` from disk. The training pipeline then:

1. forces `y = 0`,
2. resamples each line to `num_point`,
3. normalizes the resampled XYZ to unit radius,
4. applies train-time augmentation,
5. recomputes normals on the final normalized line,
6. feeds `xyz+normals` when `use_normals: true`.

This keeps feature scaling consistent across real and synthetic data even though the source files are not pre-normalized.
