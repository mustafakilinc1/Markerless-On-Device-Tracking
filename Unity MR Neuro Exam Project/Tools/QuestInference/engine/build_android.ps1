# Android arm64 build (NDK r27c clang, API 31, static libc++) -> build/android/qinfer + build/android/shaders/*.spv
# Runnable later from /data/local/tmp via adb shell (see run_on_quest.ps1). Compiles + links on this PC; cannot run here.
# Round A: -OutDir builds elsewhere (e.g. build/android_adreno) without replacing a binary another run is using.
param([string]$OutDir = '')
$ErrorActionPreference = 'Continue'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$QI = Split-Path -Parent $Here
$NDK = 'C:\Program Files\Unity\Hub\Editor\6000.3.16f1\Editor\Data\PlaybackEngines\AndroidPlayer\NDK'
$Bin = Join-Path $NDK 'toolchains\llvm\prebuilt\windows-x86_64\bin'
$CXX = Join-Path $Bin 'aarch64-linux-android31-clang++.cmd'
$Out = if ($OutDir) { $OutDir } else { Join-Path $QI 'build\android' }
New-Item -ItemType Directory -Force $Out | Out-Null

& (Join-Path $Here 'compile_shaders.ps1') -OutDir (Join-Path $Out 'shaders')
if ($LASTEXITCODE -ne 0) { exit 1 }

$Srcs = Get-ChildItem (Join-Path $Here 'src\*.cpp') | ForEach-Object { $_.FullName }
& $CXX -std=c++17 -O3 '-march=armv8.2-a+fp16+dotprod' -fPIE -pie -Wall -Wno-unused-function -static-libstdc++ `
    -I (Join-Path $Here 'src') @Srcs -ldl -o (Join-Path $Out 'qinfer')
if ($LASTEXITCODE -ne 0) { Write-Error 'NDK build failed'; exit 1 }
& (Join-Path $Bin 'llvm-strip.exe') (Join-Path $Out 'qinfer')
Write-Output "built $Out\qinfer (aarch64, API 31)"
