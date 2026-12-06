$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
Set-Location "D:\NLP_project2"

python src\run_eval.py --model easyocr   --sample-size 3000 --limit 3000 *> logs\easyocr.log
python src\run_eval.py --model doctr     --sample-size 3000 --limit 3000 *> logs\doctr.log
python src\run_eval.py --model florence2 --sample-size 3000 --limit 3000 *> logs\florence2.log
Write-Output "GPU models finished"
