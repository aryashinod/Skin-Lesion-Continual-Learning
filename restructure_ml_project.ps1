# restructure_ml_project.ps1
# Run this from C:\Users\aryas\Desktop\nitc\2025\ML Project

$ErrorActionPreference = "Continue"

$innerCode = "Class Incremental Continual Learning for Skin Lesion Classification\Class Incremental Continual Learning for Skin Lesion Classification"
$innerResults = "results-20251130T071638Z-1-001 (1)\results"

Write-Host "Creating clean folder structure..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path "docs" | Out-Null

Write-Host "Flattening code folder to repo root..." -ForegroundColor Cyan
Get-ChildItem -Path $innerCode -Force | ForEach-Object {
    Move-Item -Force $_.FullName -Destination "."
}

Write-Host "Moving results folder to repo root..." -ForegroundColor Cyan
Move-Item -Force $innerResults "results"

Write-Host "Renaming and relocating the report PDF..." -ForegroundColor Cyan
Move-Item -Force "mlproject[1].pdf" "docs\project_report.pdf" -ErrorAction SilentlyContinue

Write-Host "Removing __pycache__..." -ForegroundColor Yellow
Get-ChildItem -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

Write-Host "Removing now-empty wrapper folders..." -ForegroundColor Yellow
Remove-Item -Recurse -Force "Class Incremental Continual Learning for Skin Lesion Classification" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "results-20251130T071638Z-1-001 (1)" -ErrorAction SilentlyContinue

Write-Host "Removing zip files..." -ForegroundColor Yellow
Remove-Item -Force "Class Incremental Continual Learning for Skin Lesion Classification.zip" -ErrorAction SilentlyContinue
Remove-Item -Force "results-20251130T071638Z-1-001 (1).zip" -ErrorAction SilentlyContinue

Write-Host "`nDone. Review the new structure below:" -ForegroundColor Green
tree /F
