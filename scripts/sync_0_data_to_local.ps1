param(
    [string]$SourceDataRoot = "\\sz-fileserver\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA",
    [string]$DestinationDataRoot = "D:\laserline_0_DATA",
    [int]$Threads = 16
)

$ErrorActionPreference = "Stop"

function Invoke-RobocopyChecked {
    param(
        [string]$Source,
        [string]$Destination,
        [string[]]$ExtraArgs = @()
    )

    if (-not (Test-Path -LiteralPath $Source)) {
        throw "Source path not accessible: $Source"
    }
    if (-not (Test-Path -LiteralPath $Destination)) {
        New-Item -ItemType Directory -Path $Destination | Out-Null
    }

    $args = @(
        $Source,
        $Destination,
        "/E",
        "/XO",
        "/R:2",
        "/W:2",
        "/MT:$Threads",
        "/NP"
    ) + $ExtraArgs

    Write-Host ""
    Write-Host "robocopy $($args -join ' ')"
    & robocopy @args
    $code = $LASTEXITCODE
    if ($code -gt 7) {
        throw "robocopy failed with exit code $code"
    }
}

$realSource = Join-Path $SourceDataRoot "Real_Data\Labelled_7D"
$synSource = Join-Path $SourceDataRoot "Syn_Data\Labelled_7D"
$realDestination = Join-Path $DestinationDataRoot "Real_Data\Labelled_7D"
$synDestination = Join-Path $DestinationDataRoot "Syn_Data\Labelled_7D"

Invoke-RobocopyChecked -Source $realSource -Destination $realDestination
Invoke-RobocopyChecked `
    -Source $synSource `
    -Destination $synDestination `
    -ExtraArgs @("/XD", (Join-Path $synSource "syn_11k_5perspective_high_noice"))

Write-Host ""
Write-Host "Local 0_DATA sync finished: $DestinationDataRoot"
Write-Host "Start training with:"
Write-Host ".\scripts\run_z_classification_benchmarks.ps1 -DataRoot `"$DestinationDataRoot`""
