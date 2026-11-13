param(
    [string]$Teacher = "runs\teacher\2026-11-12_22-59-58\model_1499.pt",
    [int[]]$Seeds = @(0),
    [int]$Iters = 300
)

$env:OMNI_KIT_ACCEPT_EULA = "YES"
$py = ".\.venv312\Scripts\python.exe"
$configs = [ordered]@{
    "none"     = ""
    "lighting" = "lighting"
    "material" = "material"
    "camera"   = "camera"
    "postfx"   = "postfx"
    "scene"    = "scene"
    "all"      = "lighting,material,camera,postfx,scene"
}

foreach ($seed in $Seeds) {
    foreach ($name in $configs.Keys) {
        if (Test-Path "runs\dr_$name\seed$seed\student_$Iters.pt") { continue }
        Write-Host "=== dr_$name seed $seed"
        $a = @("scripts\distill.py", "--teacher", $Teacher, "--iters", $Iters, "--seed", $seed, "--run", "dr_$name")
        if ($configs[$name]) { $a += @("--groups", $configs[$name]) }
        & $py @a 2>&1 |
            Select-String -Pattern '^it \d*[05]0 |Traceback|Error'
    }
}
