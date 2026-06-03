# Установка зависимостей для НИРС (pip вызывается через python -m pip)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Python:" -ForegroundColor Cyan
python --version

Write-Host "`nУстановка пакетов..." -ForegroundColor Cyan
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name python314 --display-name "Python 3.14 (НИРС)"

Write-Host "`nГотово. В ноутбуке выберите ядро: Python 3.14 (НИРС)" -ForegroundColor Green
python -c "import numpy, pandas, sklearn; print('numpy', numpy.__version__, '| pandas', pandas.__version__)"
