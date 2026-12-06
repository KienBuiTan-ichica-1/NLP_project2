$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
Set-Location "D:\NLP_project2"

python src\run_eval.py --model tesseract --sample-size 2000 --limit 2000 *> logs\tesseract.log
python src\run_eval.py --model rapidocr  --sample-size 2000 --limit 2000 *> logs\rapidocr.log
Write-Output "CPU models finished"
