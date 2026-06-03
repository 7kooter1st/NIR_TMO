# НИРС: прогноз зарплаты выпускника (регрессия)

Типовое исследование по дисциплине «Технологии машинного обучения».

- **Датасет:** `student_placement_career_success_dataset_2026.csv`
- **Целевая переменная:** `Salary_LPA` (регрессия)
- **Отчёт (текст):** `report_nirs.txt` — перенесите в docx/pdf с титульным листом вуза

## Установка

На Windows команда `pip` часто **не в PATH** — используйте всегда:

```powershell
python -m pip install -r requirements.txt
```

Или один раз запустите скрипт в папке проекта:

```powershell
.\setup_env.ps1
```

### Ошибка «No module named numpy» в ноутбуке

Jupyter использует **другое ядро**, не тот Python, куда ставились пакеты.

1. Вверху ноутбука нажмите **Select Kernel** / **Выбрать ядро**.
2. Укажите **Python 3.14 (НИРС)** или интерпретатор:
   `C:\Users\максим\AppData\Local\Python\pythoncore-3.14-64\python.exe`
3. Перезапустите ядро (**Restart**) и снова выполните ячейки.

Проверка в терминале:

```powershell
python -c "import numpy; print(numpy.__version__)"
```

## Запуск

| Файл | Назначение |
|------|------------|
| `nirs_research.ipynb` | Полный анализ (шаги 1–11) |
| `train_pipeline.py` | Обучение всех моделей, `results/metrics.json` |
| `app.py` | Веб-приложение Streamlit (шаг 12) |

```bash
jupyter notebook nirs_research.ipynb
python train_pipeline.py
streamlit run app.py
```

## Структура

- `results/metrics.json` — метрики baseline и после GridSearchCV
- `results/r2_comparison.png` — сравнение R²
- `пример/` — примеры Streamlit с курса

## GitHub

Разместите репозиторий с: датасетом, ноутбуком, `app.py`, `report_nirs.txt` (и итоговым pdf/docx отчёта).
