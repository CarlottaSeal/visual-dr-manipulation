# Students for the shoulder study: distilled from the shoulder-DR teacher, with and without
# shoulder DR in the distillation env. No visual DR, so the shoulder is the only variable.
param([int[]]$Seeds = @(0, 1, 2))
$ErrorActionPreference = "Continue"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$py = ".\.venv312\Scripts\python.exe"
$teacher = (Get-ChildItem runs\dr_scratch\*\model_1499.pt | Sort-Object FullName | Select-Object -First 1).FullName
foreach ($s in $Seeds) {
    if (-not (Test-Path runs\stu_drT_drS\seed$s\student_300.pt)) {
        & $py scripts\distill.py --teacher $teacher --run stu_drT_drS --seed $s --shoulder_dr
    }
    if (-not (Test-Path runs\stu_drT_nomS\seed$s\student_300.pt)) {
        & $py scripts\distill.py --teacher $teacher --run stu_drT_nomS --seed $s
    }
}
