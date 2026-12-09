# Shoulder study teachers: three 300-iteration fine-tunes from the same checkpoint, then the DR follow-ups.
$ErrorActionPreference = "Continue"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$py = ".\.venv312\Scripts\python.exe"
$ck = "runs/teacher/2026-11-12_22-59-58/model_1499.pt"
$ident = (Get-Content results\sysid_ident.txt).Trim()
& $py scripts\train_teacher.py --iters 300 --resume $ck --name ft_nominal
& $py scripts\train_teacher.py --iters 300 --resume $ck --name ft_ident --shoulder $ident
& $py scripts\train_teacher.py --iters 300 --resume $ck --name ft_dr --shoulder_dr
# the DR fine-tune continued to 1500 iterations, and shoulder DR from scratch (2 seeds)
& $py scripts\train_teacher.py --iters 1200 --resume (Get-ChildItem runs\ft_dr\*\model_1798.pt | Select-Object -Last 1).FullName --name ft_dr_long --shoulder_dr
& $py scripts\train_teacher.py --name dr_scratch --shoulder_dr --seed 42
& $py scripts\train_teacher.py --name dr_scratch --shoulder_dr --seed 1
# the DR fine-tune with the action noise reset to 1 (seed 0 runs 1500 iterations; 300 is model_1800)
& $py scripts\train_teacher.py --iters 1500 --resume $ck --name ft_dr_std1 --shoulder_dr --reset_std 1.0
& $py scripts\train_teacher.py --iters 300 --seed 1 --resume $ck --name ft_dr_std1_s1 --shoulder_dr --reset_std 1.0
