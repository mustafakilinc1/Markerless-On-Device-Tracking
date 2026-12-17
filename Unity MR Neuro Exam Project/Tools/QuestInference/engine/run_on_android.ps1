# Deploy + run qinfer on ANY adb Android device (Pixel, Quest, ...). Device-agnostic: oculus perf props are set ONLY on Quest.
# Usage: powershell -ExecutionPolicy Bypass -File engine/run_on_android.ps1 -Serial <adb serial> -Steps push,info
#   Steps: push (binary, shaders, weights, test inputs only), info, shell (run -Cmd on device in the qinfer dir), pull (-Remote -Local)
# Note: always use PowerShell (NOT Git Bash: MSYS rewrites /data/... paths). Wrap long device runs in 'timeout' (-Cmd "timeout 600 ...").
param(
    [Parameter(Mandatory = $true)][string]$Serial,
    [string[]]$Steps = @('push', 'info'),
    [string]$Tag = 'device',
    [string]$Cmd = '',
    [string]$Remote = '',
    [string]$Local = ''
)
# powershell -File passes "-Steps push,info" as ONE string: split it (found in round 2: steps silently did nothing)
$Steps = @($Steps | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$ErrorActionPreference = 'Continue'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$QI = Split-Path -Parent $Here
$Adb = 'C:\Program Files\Unity\Hub\Editor\6000.3.16f1\Editor\Data\PlaybackEngines\AndroidPlayer\SDK\platform-tools\adb.exe'
$Dev = '/data/local/tmp/qinfer'
function A { & $Adb -s $Serial @args }
$model = (A shell getprop ro.product.model).Trim()
$isQuest = ($model -match 'Quest') -or ((A shell getprop ro.product.manufacturer).Trim() -match 'Oculus|Meta')
Write-Output "device: $model (quest=$isQuest)"
if ($Steps -contains 'push') {
    A shell mkdir -p "$Dev/shaders" "$Dev/data/tests" "$Dev/results"
    A push (Join-Path $QI 'build\android\qinfer') "$Dev/qinfer" | Out-Null
    A shell chmod 755 "$Dev/qinfer"
    foreach ($s in Get-ChildItem (Join-Path $QI 'build\android\shaders\*.spv')) { A push $s.FullName "$Dev/shaders/" | Out-Null }
    A push (Join-Path $QI 'data\weights.bin') "$Dev/data/weights.bin" | Out-Null
    A push (Join-Path $QI 'data\weights.json') "$Dev/data/weights.json" | Out-Null
    A push (Join-Path $QI 'data\tests\inputs') "$Dev/data/tests/" | Out-Null   # inputs only (~16 MB); never the reference tree
}
if ($Steps -contains 'info') {
    A shell "cd $Dev && ./qinfer info --json $Dev/results/device_$Tag.json"
    A pull "$Dev/results/device_$Tag.json" (Join-Path $QI "results\device_$Tag.json")
}
if ($Steps -contains 'shell') { A shell "cd $Dev && $Cmd" }
if ($Steps -contains 'pull') { A pull $Remote $Local }
