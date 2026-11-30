# AntifraudML: выявление мошеннических карточных транзакций

Учебный Python-проект обучает модель RandomForest (с балансировкой SMOTE) на датасете
Credit Card Fraud Detection и сохраняет метрики качества для класса «мошенничество»
(precision, recall, F1, PR-AUC, ROC-AUC) в папку `reports/`.

Для кого: проверяющие и аналитики, которым нужно воспроизвести эксперимент ВКР.

## Ожидаемый результат
После запуска в консоли появится примерно такой вывод:

    Loaded <N> rows from data/raw/creditcard.csv
    metric / value (precision, recall, f1, pr_auc, roc_auc)
    Saved reports to reports/

и файлы в `reports/`: `metrics.csv`, `confusion_matrix.csv`, `feature_importances.csv`,
`correlation_with_class.csv`, `pr_curve.png`.

## Требования
- Python 3.12 (проверено на 3.12)
- Датасет `creditcard.csv` (см. `data/README.md`)

## Quick Start (macOS / Linux)

    git clone https://github.com/lyaunbaeva/AntifraudML.git
    cd AntifraudML
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    # положите creditcard.csv в data/raw/
    .venv/bin/python -m src.pipeline
    .venv/bin/python -m pytest

Windows: `py -m venv .venv`, затем `.venv\Scripts\python -m ...` вместо `.venv/bin/python -m ...`.

## Структура

    data/        описание данных; сырой CSV лежит в data/raw/ и не коммитится
    src/         воспроизводимый код (src/pipeline.py - единая точка входа)
    notebooks/   исследовательский ноутбук (EDA и первые эксперименты)
    reports/     итоговые таблицы и графики
    tests/       проверка основного сценария на синтетических данных

## Порядок воспроизведения
1. `notebooks/01_antifraud_models.ipynb` - исследование и первые эксперименты.
2. `python -m src.pipeline` - итоговый воспроизводимый пайплайн:
   чтение данных -> разбиение train/test (80/20, stratify, random_state=42) ->
   масштабирование Time и Amount (RobustScaler, обучается только на train) ->
   SMOTE только на train -> RandomForest (200 деревьев) -> метрики на test.

## Ограничения
- Порог классификации по умолчанию 0,5; выбор порога под операционные затраты в проекте не выполнен.
- Прогноз модели не является операционным решением: подозрительные транзакции требуют ручной проверки.
- Данные анонимизированы, результаты не переносятся на другие банки без повторной оценки.

## Лицензия и обратная связь
Код: MIT (см. `LICENSE`). Условия использования данных: см. `data/README.md`.
Вопросы и ошибки: раздел Issues репозитория.

## Результаты (test, random_state=42)
| Метрика | Значение |
|---|---|
| Precision (fraud) | 0,871 |
| Recall (fraud) | 0,827 |
| F1 (fraud) | 0,848 |
| PR-AUC | 0,874 |
| ROC-AUC | 0,983 |

Порог классификации 0,5. Значения могут незначительно отличаться при другой версии библиотек.
