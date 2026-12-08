# Fine-tune the state teacher on three shoulder plants, 300 iterations each from the same checkpoint.
$ErrorActionPreference = "Continue"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$py = ".\.venv312\Scripts\python.exe"
$ck = "runs/teacher/2026-11-12_22-59-58/model_1499.pt"
$ident = (Get-Content results\sysid_ident.txt).Trim()
& $py scripts\train_teacher.py --iters 300 --resume $ck --name ft_nominal
& $py scripts\train_teacher.py --iters 300 --resume $ck --name ft_ident --shoulder $ident
& $py scripts\train_teacher.py --iters 300 --resume $ck --name ft_dr --shoulder_dr
