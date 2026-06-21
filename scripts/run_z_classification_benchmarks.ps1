param(
    [string]$Python = "C:\Users\marco.schneider\.conda\envs\SenRob\python.exe",
    [string]$DataRoot = "",
    [string]$RealRoot = "",
    [string]$SynRoot = "",
    [string]$ExcludedSynRoot = "",
    [string]$BenchmarkSuffix = "",
    [int]$PreflightSampleChecks = 8,
    [int]$PreflightBatchSize = 2,
    [int]$ProgressEvery = 5000,
    [int]$Epoch = 0,
    [switch]$UseCpu,
    [switch]$SkipPreflight,
    [switch]$PreflightOnly
)

$ErrorActionPreference = "Stop"

function Resolve-RepoRoot {
    $scriptPath = $MyInvocation.ScriptName
    if ([string]::IsNullOrWhiteSpace($scriptPath)) {
        $scriptPath = $MyInvocation.MyCommand.Path
    }
    Split-Path -Parent (Split-Path -Parent $scriptPath)
}

function Invoke-Step {
    param(
        [string]$Label,
        [string[]]$Command
    )

    Write-Host ""
    Write-Host "=== $Label ==="
    Write-Host ($Command -join " ")
    $exe = $Command[0]
    $arguments = @($Command | Select-Object -Skip 1)
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

function Assert-PathExists {
    param(
        [string]$Path,
        [string]$Description
    )

    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Missing $Description`: $Path"
    }
}

function Assert-BenchmarkArtifacts {
    param(
        [string]$BenchmarkName,
        [string[]]$Models
    )

    $benchmarkRoot = Join-Path "log\classification\benchmarks" $BenchmarkName
    Assert-PathExists $benchmarkRoot "benchmark root"
    Assert-PathExists (Join-Path $benchmarkRoot "benchmark.log") "benchmark log"
    Assert-PathExists (Join-Path $benchmarkRoot "summary.json") "benchmark summary JSON"
    Assert-PathExists (Join-Path $benchmarkRoot "summary.csv") "benchmark summary CSV"

    foreach ($model in $Models) {
        $runRoot = Join-Path $benchmarkRoot $model
        Assert-PathExists $runRoot "model run root for $model"
        Assert-PathExists (Join-Path $runRoot "resolved_config.yaml") "resolved config for $model"
        Assert-PathExists (Join-Path $runRoot "train_val_split_manifest.json") "split manifest for $model"
        Assert-PathExists (Join-Path $runRoot "history.csv") "history CSV for $model"
        Assert-PathExists (Join-Path $runRoot "best_metrics.json") "best metrics JSON for $model"
        Assert-PathExists (Join-Path $runRoot "checkpoints\best_model.pth") "best checkpoint for $model"
        Assert-PathExists (Join-Path $runRoot "logs\$model.txt") "training log for $model"
    }
}

function Join-DataPath {
    param(
        [string]$Root,
        [string]$Child
    )

    if ($Root.EndsWith("\") -or $Root.EndsWith("/")) {
        return "$Root$Child"
    }
    return "$Root\$Child"
}

function Resolve-DataRoots {
    $defaultDataRoot = "\\sz-fileserver\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA"

    if ([string]::IsNullOrWhiteSpace($DataRoot)) {
        $DataRoot = $defaultDataRoot
    }
    if ([string]::IsNullOrWhiteSpace($RealRoot)) {
        $RealRoot = Join-DataPath $DataRoot "Real_Data\Labelled_7D"
    }
    if ([string]::IsNullOrWhiteSpace($SynRoot)) {
        $SynRoot = Join-DataPath $DataRoot "Syn_Data\Labelled_7D"
    }
    if ([string]::IsNullOrWhiteSpace($ExcludedSynRoot)) {
        $ExcludedSynRoot = Join-DataPath $SynRoot "syn_11k_5perspective_high_noice"
    }

    @{
        DataRoot = $DataRoot
        RealRoot = $RealRoot
        SynRoot = $SynRoot
        ExcludedSynRoot = $ExcludedSynRoot
    }
}

function Assert-DataRoots {
    param(
        [hashtable]$Roots
    )

    $requiredRoots = @(
        $Roots.RealRoot,
        $Roots.SynRoot,
        $Roots.ExcludedSynRoot
    )

    foreach ($root in $requiredRoots) {
        if (-not (Test-Path -LiteralPath $root)) {
            throw "Required data path is not accessible: $root. Current DataRoot is '$($Roots.DataRoot)'. Run 'net use', remap Z:, or pass -DataRoot/-RealRoot/-SynRoot with an accessible path."
        }
    }
}

function New-ResolvedConfig {
    param(
        [string]$TemplatePath,
        [string]$OutputPath,
        [hashtable]$Roots
    )

    $defaultRealRoot = "\\sz-fileserver\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA\Real_Data\Labelled_7D"
    $defaultSynRoot = "\\sz-fileserver\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA\Syn_Data\Labelled_7D"
    $defaultExcludedSynRoot = "\\sz-fileserver\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA\Syn_Data\Labelled_7D\syn_11k_5perspective_high_noice"

    $content = Get-Content -LiteralPath $TemplatePath -Raw
    $content = $content.Replace($defaultExcludedSynRoot, $Roots.ExcludedSynRoot)
    $content = $content.Replace($defaultRealRoot, $Roots.RealRoot)
    $content = $content.Replace($defaultSynRoot, $Roots.SynRoot)

    $parent = Split-Path -Parent $OutputPath
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent | Out-Null
    }
    Set-Content -LiteralPath $OutputPath -Value $content -Encoding UTF8
}

$repoRoot = Resolve-RepoRoot
Set-Location $repoRoot
$env:LASERLINE_RUNTIME_REEXEC = "1"
$env:PYTHONUNBUFFERED = "1"

Assert-PathExists $Python "SenRob Python interpreter"
$roots = Resolve-DataRoots
Assert-DataRoots $roots

Write-Host "Using data roots:"
Write-Host "  DataRoot: $($roots.DataRoot)"
Write-Host "  RealRoot: $($roots.RealRoot)"
Write-Host "  SynRoot: $($roots.SynRoot)"
Write-Host "  ExcludedSynRoot: $($roots.ExcludedSynRoot)"

$generatedConfigDir = Join-Path "debug\generated_training_configs" (Get-Date -Format "yyyyMMdd_HHmmss")

$jobs = @(
    @{
        Name = "z_all_real_syn"
        TemplateConfig = "configs\classification_z_all_real_syn.yaml"
    },
    @{
        Name = "z_real_only"
        TemplateConfig = "configs\classification_z_real_only.yaml"
    },
    @{
        Name = "z_syn_only"
        TemplateConfig = "configs\classification_z_syn_only.yaml"
    }
)

$models = @("pointnet_cls", "pointnet2_cls_ssg", "pointnet2_cls_msg")
$startedAt = Get-Date -Format "yyyyMMdd_HHmmss"
if ([string]::IsNullOrWhiteSpace($BenchmarkSuffix)) {
    $BenchmarkSuffix = $startedAt
}

foreach ($job in $jobs) {
    Assert-PathExists $job.TemplateConfig "template config for $($job.Name)"
    $resolvedConfig = Join-Path $generatedConfigDir "$($job.Name).yaml"
    New-ResolvedConfig $job.TemplateConfig $resolvedConfig $roots
    Assert-PathExists $resolvedConfig "resolved config for $($job.Name)"

    if (-not $SkipPreflight) {
        $preflightCommand = @(
            $Python,
            "data_utils\preflight_classification_training.py",
            "--config",
            $resolvedConfig,
            "--sample-checks",
            [string]$PreflightSampleChecks,
            "--batch-size",
            [string]$PreflightBatchSize,
            "--progress-every",
            [string]$ProgressEvery
        )
        if ($UseCpu) {
            $preflightCommand += "--use_cpu"
        }
        Invoke-Step "PREFLIGHT $($job.Name)" $preflightCommand
    }

    if ($PreflightOnly) {
        continue
    }

    $benchmarkName = "$($job.Name)_$BenchmarkSuffix"
    $benchmarkCommand = @(
        $Python,
        "benchmark_classification_models.py",
        "--config",
        $resolvedConfig,
        "--benchmark_name",
        $benchmarkName
    )
    if ($Epoch -gt 0) {
        $benchmarkCommand += "--epoch"
        $benchmarkCommand += [string]$Epoch
    }
    if ($UseCpu) {
        $benchmarkCommand += "--use_cpu"
    }

    Invoke-Step "BENCHMARK $($job.Name)" $benchmarkCommand
    Assert-BenchmarkArtifacts $benchmarkName $models
    Write-Host "Verified benchmark artifacts for $benchmarkName"
}

Write-Host ""
if ($PreflightOnly) {
    Write-Host "All requested preflights completed."
} else {
    Write-Host "All benchmarks completed and artifacts verified."
}
