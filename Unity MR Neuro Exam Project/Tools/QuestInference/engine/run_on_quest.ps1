# Deploy + run qinfer on a Quest 3 over adb.
# Usage: powershell -ExecutionPolicy Bypass -File engine/run_on_quest.ps1 -Serial <serial> -Steps push,info,tune,run,bench
# Offline validation: powershell -ExecutionPolicy Bypass -File engine/run_on_quest.ps1 -Preflight
# For the full-precision baseline: -Variant oc4px4 -Precision fp32 -Name quest_fp32
#   'tune' runs `qinfer tune` ON the headset (Quest-optimal tiles) -> results/tune_quest3_<precision>.json, which run/bench then load.
#        [-Name engine_v1_quest] [-CpuLevel 4] [-GpuLevel 5]
# Prereq: engine/build_android.ps1 done; Quest in developer mode, USB debugging authorised (adb devices shows it).
# Perf levels: 'adb shell setprop debug.oculus.cpuLevel N' / 'debug.oculus.gpuLevel N' fix the CPU/GPU clock level
#   (Quest 3 levels are 0..5 per Meta docs; verify on device). They reset on reboot and apply to the whole system,
#   so record what you used with every benchmark. A headless adb binary is not a VR app: the headset may
#   sleep when not worn -> keep it awake with the proximity override:
#   adb shell am broadcast -a com.oculus.vrpowermanager.prox_close   (undo: ...automation_disable)
#   GPU clocks can be checked (root not needed on some builds): adb shell cat /sys/class/kgsl/kgsl-3d0/gpuclk
# NOTE: in the real app the GPU is shared with VR rendering + compositor at 72-120 Hz; these CLI numbers are an upper bound.
[CmdletBinding(DefaultParameterSetName = 'Device')]
param(
    [Parameter(Mandatory = $true, ParameterSetName = 'Device')][string]$Serial,
    [Parameter(Mandatory = $true, ParameterSetName = 'Preflight')][switch]$Preflight,
    [string[]]$Steps = @('push', 'info', 'run', 'bench'),
    [ValidatePattern('^[a-zA-Z0-9_]+$')][string]$Variant = 'oc4px4',
    [int]$Iters = 200,
    [int]$Warmup = 50,
    [ValidatePattern('^[a-zA-Z0-9_]+$')][string]$Name,
    [ValidateSet('fp32','f16s','f16','f16a','mix')][string]$Precision = 'fp32',
    [switch]$Fp16Weights,
    [int]$CpuLevel = -1,
    [int]$GpuLevel = -1
)
# powershell -File passes "-Steps push,info" as ONE string: split it (found in round 2: steps silently did nothing)
$Steps = @($Steps | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$ErrorActionPreference = 'Stop'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$QI = Split-Path -Parent $Here
$Adb = 'C:\Program Files\Unity\Hub\Editor\6000.3.16f1\Editor\Data\PlaybackEngines\AndroidPlayer\SDK\platform-tools\adb.exe'
$Dev = '/data/local/tmp/qinfer'
$Py = Join-Path $QI '.venv\Scripts\python.exe'

if ($Preflight) {
    & $Py (Join-Path $Here 'check_quest_package.py')
    if ($LASTEXITCODE -ne 0) { throw 'Quest package preflight failed' }
    return
}

function Invoke-QuestAdb {
    & $Adb -s $Serial @args
    if ($LASTEXITCODE -ne 0) { throw "adb failed ($LASTEXITCODE): $args" }
}

$model = (Invoke-QuestAdb shell getprop ro.product.model).Trim()
if ($model -ne 'Quest 3') { throw "Device reports '$model'. Select the Quest 3 ADB serial." }
Write-Output $model

if ($CpuLevel -ge 0) { Invoke-QuestAdb shell setprop debug.oculus.cpuLevel $CpuLevel }
if ($GpuLevel -ge 0) { Invoke-QuestAdb shell setprop debug.oculus.gpuLevel $GpuLevel }
Write-Output ("cpuLevel=" + (Invoke-QuestAdb shell getprop debug.oculus.cpuLevel) + " gpuLevel=" + (Invoke-QuestAdb shell getprop debug.oculus.gpuLevel))

if ($Steps -contains 'push') {
    Invoke-QuestAdb shell mkdir -p "$Dev/shaders" "$Dev/data/tests" "$Dev/results"
    Invoke-QuestAdb push (Join-Path $QI 'build\android\qinfer') "$Dev/qinfer"
    Invoke-QuestAdb shell chmod 755 "$Dev/qinfer"
    Invoke-QuestAdb push (Join-Path $QI 'build\android\shaders') "$Dev/"
    Invoke-QuestAdb push (Join-Path $QI 'data\weights.bin') "$Dev/data/weights.bin"
    Invoke-QuestAdb push (Join-Path $QI 'data\weights.json') "$Dev/data/weights.json"
    Invoke-QuestAdb push (Join-Path $QI 'data\tests\inputs') "$Dev/data/tests/"
}
if ($Steps -contains 'info') {
    Invoke-QuestAdb shell "cd $Dev && ./qinfer info --json $Dev/results/device_quest3.json"
    Invoke-QuestAdb pull "$Dev/results/device_quest3.json" (Join-Path $QI 'results\device_quest3.json')
}
$WeightArg = ''
$WeightTag = 'native_weights'
if ($Precision -eq 'f16s' -and !$Fp16Weights) {
    $WeightArg = '--w32'
    $WeightTag = 'w32'
}
$Options = "--variant $Variant --precision $Precision $WeightArg"
if (!$Name) { $Name = "quest_${Variant}_${Precision}_${WeightTag}" }
$TuneName = "tune_quest3_${Variant}_${Precision}_${WeightTag}.json"
$TuneDev = "$Dev/results/$TuneName"
$TuneArg = ''
if ($Steps -contains 'tune') {
    Invoke-QuestAdb shell "cd $Dev && ./qinfer tune $Options --out $TuneDev"
    Invoke-QuestAdb pull $TuneDev (Join-Path $QI "results/$TuneName")
}
if (($Steps -contains 'run') -or ($Steps -contains 'bench')) {
    $TuneArg = Invoke-QuestAdb shell "if test -f $TuneDev; then echo --tune $TuneDev; fi"
}
if ($Steps -contains 'run') {
    $RunId = [Guid]::NewGuid().ToString('N')
    $Local = Join-Path $QI "build\quest_out_$RunId"
    $Compare = Join-Path $QI "results\compare_$Name.json"
    Invoke-QuestAdb shell "cd $Dev && ./qinfer run --tests data/tests/inputs --out out_$RunId $Options $TuneArg"
    Invoke-QuestAdb pull "$Dev/out_$RunId" $Local
    & $Py (Join-Path $QI 'tools\compare.py') $Local --out $Compare --strict --gate-presence 0.5
    if ($LASTEXITCODE -ne 0) { throw 'Quest comparison failed' }
    $Comparison = Get-Content -Raw -LiteralPath $Compare | ConvertFrom-Json
    if (!$Comparison.budget.pass -or $Comparison.n_cases -ne 37) { throw 'Quest strict 37-case accuracy check failed' }
}
if ($Steps -contains 'bench') {
    Invoke-QuestAdb shell "cd $Dev && ./qinfer bench --iters $Iters --warmup $Warmup $Options $TuneArg --name $Name --results $Dev/results"
    Invoke-QuestAdb pull "$Dev/results/$Name.json" (Join-Path $QI "results\$Name.json")
}
