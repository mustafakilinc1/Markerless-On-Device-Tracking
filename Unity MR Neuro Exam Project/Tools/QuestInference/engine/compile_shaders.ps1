# Compiles engine/shaders/*.comp -> <OutDir>/<name>.spv with the NDK glslc (target vulkan1.1) and validates with spirv-val.
# A shader may declare compile-time variants with one header line:
#   // @variants: f32 | f16s:STORE_F16 | f16:STORE_F16,MATH_F16
# Each entry 'suffix[:DEF1,DEF2]' is compiled to <name>__<suffix>.spv with -DDEF1 -DDEF2 (precision / input-layout variants).
# Tile and workgroup sizes are NOT compiled in: they are specialization constants set at pipeline creation (see qinfer tune).
param([Parameter(Mandatory = $true)][string]$OutDir)
$ErrorActionPreference = 'Continue'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$NDK = 'C:\Program Files\Unity\Hub\Editor\6000.3.16f1\Editor\Data\PlaybackEngines\AndroidPlayer\NDK'
$Tools = Join-Path $NDK 'shader-tools\windows-x86_64'
New-Item -ItemType Directory -Force $OutDir | Out-Null
$n = 0
foreach ($f in Get-ChildItem (Join-Path $Here 'shaders\*.comp')) {
    $jobs = @()
    $vl = Select-String -Path $f.FullName -Pattern '^//\s*@variants:\s*(.+)$' | Select-Object -First 1
    if ($vl) {
        foreach ($e in ($vl.Matches[0].Groups[1].Value -split '\|')) {
            $e = $e.Trim(); if (-not $e) { continue }
            $parts = $e -split ':', 2
            $defs = @()
            if ($parts.Count -gt 1 -and $parts[1].Trim()) { $defs = @($parts[1].Trim() -split ',' | ForEach-Object { '-D' + $_.Trim() }) }
            $jobs += , @(($f.BaseName + '__' + $parts[0].Trim()), $defs)
        }
    } else { $jobs += , @($f.BaseName, @()) }
    foreach ($j in $jobs) {
        $spv = Join-Path $OutDir ($j[0] + '.spv')
        $defs = @($j[1])
        & (Join-Path $Tools 'glslc.exe') -fshader-stage=compute --target-env=vulkan1.1 -O -I (Join-Path $Here 'shaders') @defs -o $spv $f.FullName
        if ($LASTEXITCODE -ne 0) { Write-Error "glslc failed: $($j[0])"; exit 1 }
        & (Join-Path $Tools 'spirv-val.exe') --target-env vulkan1.1 $spv
        if ($LASTEXITCODE -ne 0) { Write-Error "spirv-val failed: $($j[0])"; exit 1 }
        $n++
    }
}
Write-Output "shaders: $n compiled + validated -> $OutDir"
