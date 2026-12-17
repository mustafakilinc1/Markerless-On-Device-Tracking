# Host build (Windows x64, MSVC) -> build/win/qinfer.exe + build/win/shaders/*.spv
# Usage: powershell -ExecutionPolicy Bypass -File engine/build_win.ps1 [-Debug]
param([switch]$Debug)
$ErrorActionPreference = 'Continue'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$QI = Split-Path -Parent $Here
$NDK = 'C:\Program Files\Unity\Hub\Editor\6000.3.16f1\Editor\Data\PlaybackEngines\AndroidPlayer\NDK'
$VkInc = Join-Path $NDK 'toolchains\llvm\prebuilt\windows-x86_64\sysroot\usr\include'
$VcVars = 'C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat'
$Out = Join-Path $QI 'build\win'
New-Item -ItemType Directory -Force (Join-Path $Out 'obj') | Out-Null

& (Join-Path $Here 'compile_shaders.ps1') -OutDir (Join-Path $Out 'shaders')
if ($LASTEXITCODE -ne 0) { exit 1 }

# Copy only the Vulkan headers out of the NDK sysroot (the sysroot's libc headers must not shadow MSVC's).
$Inc = Join-Path $Out 'include'
New-Item -ItemType Directory -Force $Inc | Out-Null
Copy-Item -Recurse -Force (Join-Path $VkInc 'vulkan') $Inc
Copy-Item -Recurse -Force (Join-Path $VkInc 'vk_video') $Inc

$Opt = if ($Debug) { '/Od /Zi' } else { '/O2' }
$Srcs = (Get-ChildItem (Join-Path $Here 'src\*.cpp') | ForEach-Object { '"' + $_.FullName + '"' }) -join ' '
$Bat = Join-Path $Out 'build.bat'
@"
@echo off
call "$VcVars" >nul || exit /b 1
cl /nologo /std:c++17 $Opt /EHsc /W3 /MT /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /I"$Inc" /I"$Here\src" $Srcs /Fo"$Out\obj\\" /Fe"$Out\qinfer.exe"
"@ | Set-Content -Encoding ascii $Bat
cmd /c "`"$Bat`""
if ($LASTEXITCODE -ne 0) { Write-Error 'MSVC build failed'; exit 1 }
Write-Output "built $Out\qinfer.exe"
