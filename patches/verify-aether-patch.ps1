<#
.SYNOPSIS
    Disposable-clone verifier for patches/aether-native-clean-room-css.patch.
    Never modifies C:\github\Aether directly.
#>
[CmdletBinding()]
param(
    [string]$AetherRepo = "C:\github\Aether",
    [string]$PatchPath = "",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($PatchPath)) {
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $PatchPath = Join-Path $scriptDir "aether-native-clean-room-css.patch"
}

if (-not (Test-Path -LiteralPath $AetherRepo)) {
    throw "Aether repository not found at '$AetherRepo'"
}
if (-not (Test-Path -LiteralPath $PatchPath)) {
    throw "Patch file not found at '$PatchPath'"
}

Write-Host "==> Checking C:\github\Aether tracked working tree is clean..."
& git -C $AetherRepo diff --exit-code
if ($LASTEXITCODE -ne 0) {
    throw "Aether repo at '$AetherRepo' has uncommitted tracked modifications; refusing to run."
}

Write-Host "==> Running git apply --check on '$AetherRepo'..."
& git -C $AetherRepo apply --check $PatchPath
if ($LASTEXITCODE -ne 0) {
    throw "git apply --check failed with exit code $LASTEXITCODE"
}

$tempWork = Join-Path ([System.IO.Path]::GetTempPath()) ("aether-clean-room-verify-" + [System.Guid]::NewGuid().ToString("N"))
$origLocation = Get-Location

try {
    Write-Host "==> Cloning '$AetherRepo' to disposable directory '$tempWork'..."
    & git clone --quiet $AetherRepo $tempWork
    if ($LASTEXITCODE -ne 0) {
        throw "git clone failed with exit code $LASTEXITCODE"
    }

    Write-Host "==> Applying patch inside disposable clone..."
    & git -C $tempWork apply --whitespace=nowarn $PatchPath
    if ($LASTEXITCODE -ne 0) {
        throw "git apply inside disposable clone failed with exit code $LASTEXITCODE"
    }

    Set-Location $tempWork

    Write-Host "==> Running cargo check (vello-cpu-softbuffer minimal feature matrix)..."
    & cargo check -p aether-native-dom -p aether-native --no-default-features --features "vello-cpu-softbuffer,net,html,accessibility,tracing"
    if ($LASTEXITCODE -ne 0) {
        throw "cargo check (--no-default-features) failed with exit code $LASTEXITCODE"
    }

    Write-Host "==> Running cargo check (default features)..."
    & cargo check -p aether-native-dom -p aether-native
    if ($LASTEXITCODE -ne 0) {
        throw "cargo check (default features) failed with exit code $LASTEXITCODE"
    }

    if (-not $SkipTests) {
        Write-Host "==> Running cargo test -p aether-native-dom --lib..."
        & cargo test -p aether-native-dom --lib
        if ($LASTEXITCODE -ne 0) {
            throw "cargo test -p aether-native-dom --lib failed with exit code $LASTEXITCODE"
        }

        Write-Host "==> Running cargo test -p aether-native --lib..."
        & cargo test -p aether-native --lib
        if ($LASTEXITCODE -ne 0) {
            throw "cargo test -p aether-native --lib failed with exit code $LASTEXITCODE"
        }
    }

    Write-Host "==> Auditing cargo tree for forbidden MPL/GPL/LGPL or stylo/blitz crates..."
    $treeLines = & cargo tree -p aether-native -p aether-native-dom -e normal --format "{p} [{l}]"
    if ($LASTEXITCODE -ne 0) {
        throw "cargo tree failed with exit code $LASTEXITCODE"
    }

    $mplHits = $treeLines | Select-String -CaseSensitive -Pattern '\b(MPL|GPL|LGPL)'
    if ($mplHits) {
        $mplHits | ForEach-Object { Write-Error $_.Line }
        throw "Forbidden copyleft/MPL license detected in resolved dependency tree."
    }

    $crateHits = $treeLines | Select-String -CaseSensitive -Pattern '(^|\s)(stylo|cssparser|selectors|blitz-dom|blitz-html|blitz-paint|blitz-shell|to_shmem|app_units|dtoa-short|uluru)\s'
    if ($crateHits) {
        $crateHits | ForEach-Object { Write-Error $_.Line }
        throw "Forbidden legacy CSS/Stylo/Blitz crate detected in resolved dependency tree."
    }

    Write-Host "==> PASS: 0 MPL/GPL/LGPL licenses, 0 forbidden crates, all checks/tests passed."
}
finally {
    Set-Location $origLocation
    if (Test-Path -LiteralPath $tempWork) {
        Write-Host "==> Cleaning up disposable directory '$tempWork'..."
        Remove-Item -LiteralPath $tempWork -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Host "==> Re-verifying '$AetherRepo' tracked working tree remains clean..."
    & git -C $AetherRepo diff --exit-code
    if ($LASTEXITCODE -ne 0) {
        throw "Aether repo '$AetherRepo' was unexpectedly modified!"
    }
}
