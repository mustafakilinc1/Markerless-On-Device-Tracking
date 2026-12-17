# Builds the native plugin and packages the model and shaders next to it.
param([ValidateSet('Android', 'Windows')][string]$Target = 'Android')
$ErrorActionPreference = 'Stop'
$Here = $PSScriptRoot
$Qi = Split-Path -Parent $Here
$Ndk = 'C:\Program Files\Unity\Hub\Editor\6000.3.16f1\Editor\Data\PlaybackEngines\AndroidPlayer\NDK'
$Llvm = Join-Path $Ndk 'toolchains\llvm\prebuilt\windows-x86_64'
$Out = Join-Path $Qi ('build\plugin\' + $Target.ToLowerInvariant())
New-Item -ItemType Directory -Force $Out, (Join-Path $Out 'data') | Out-Null
foreach ($File in 'weights.bin', 'weights.json') {
    Copy-Item -LiteralPath (Join-Path $Qi "data\$File") -Destination (Join-Path $Out 'data')
}
$ShaderCompiler = Join-Path $Here 'compile_shaders.ps1'
& powershell -NoProfile -ExecutionPolicy Bypass -File $ShaderCompiler -OutDir (Join-Path $Out 'shaders')
if ($LASTEXITCODE -ne 0) { throw 'Shader compilation failed' }
$Sources = @(Get-ChildItem (Join-Path $Here 'src\*.cpp') -Exclude 'main.cpp' | ForEach-Object FullName)
$Sources += Join-Path $Here 'plugin\qinfer_plugin.cpp'
$Include = Join-Path $Here 'src'
if ($Target -eq 'Android') {
    $Library = Join-Path $Out 'libqinfer_unity.so'
    $Compiler = Join-Path $Llvm 'bin\aarch64-linux-android31-clang++.cmd'
    & $Compiler -std=c++17 -O3 -DQINFER_PLUGIN -fvisibility=hidden -shared -fPIC -static-libstdc++ '-Wl,-soname,libqinfer_unity.so' "-I$Include" @Sources -ldl -o $Library
    if ($LASTEXITCODE -ne 0) { throw 'Android plugin build failed' }
} else {
    $Library = Join-Path $Out 'qinfer_unity.dll'
    $VcVars = @('C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat',
                'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat') |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    $Headers = Join-Path $Out 'include'
    New-Item -ItemType Directory -Force $Headers | Out-Null
    foreach ($Directory in 'vulkan', 'vk_video') {
        Copy-Item -Recurse -Force (Join-Path $Llvm "sysroot\usr\include\$Directory") $Headers
    }
    $QuotedSources = ($Sources | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $Build = Join-Path $Out 'build.bat'
    @"
@echo off
call "$VcVars" >nul || exit /b 1
cl /nologo /LD /std:c++17 /O2 /EHsc /MT /DQINFER_PLUGIN /DNOMINMAX /I"$Headers" /I"$Include" $QuotedSources /Fe"$Library"
"@ | Set-Content -LiteralPath $Build -Encoding ascii
    Push-Location -LiteralPath $Out
    try {
        & cmd /c "`"$Build`""
        if ($LASTEXITCODE -ne 0) { throw 'Windows plugin build failed' }
    } finally {
        Pop-Location
    }
}
Write-Output "Built $Library"
