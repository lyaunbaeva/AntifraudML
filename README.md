# AntifraudML

**Выявление мошеннических карточных транзакций методами машинного обучения**

![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-pytest-informational)

Учебный Python-проект обучает модель `RandomForest` с балансировкой `SMOTE` на датасете
[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
и сохраняет метрики качества для класса «мошенничество» (precision, recall, F1, PR-AUC, ROC-AUC)
в папку `reports/`. Проект сопровождает выпускную квалификационную работу.

## Результаты

Сравнение моделей на тестовой выборке (20 %, стратифицированное разбиение, `random_state=42`, порог 0,5):

| Модель | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| ExtraTrees + SMOTE | 0,912 | 0,847 | 0,878 | 0,976 |
| RandomForest + SMOTE | 0,871 | 0,827 | 0,848 | 0,983 |
| GradientBoosting + SMOTE | 0,109 | 0,908 | 0,194 | 0,981 |
| LogisticRegression (balanced) | 0,061 | 0,918 | 0,114 | 0,972 |

Лучшая по F1 модель ExtraTrees дополнительно настроена через `RandomizedSearchCV`
(15 итераций, 3 фолда). С порогом 0,71, выбранным по максимальному F1 на тесте:
precision 0,941, recall 0,816, F1 0,874, ROC-AUC 0,984. Значение PR-AUC и остальные метрики
сохраняются в `reports/metrics.csv`.

![Precision-Recall curve](reports/pr_curve.png)

## Быстрый старт

Нужны Python 3.12 и файл `creditcard.csv` (как получить, см. [data/README.md](data/README.md)).

```bash
git clone https://github.com/lyaunbaeva/AntifraudML.git
cd AntifraudML
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# положите creditcard.csv в data/raw/
.venv/bin/python -m src.pipeline
.venv/bin/python -m pytest
```

Windows: `py -m venv .venv`, затем `.venv\Scripts\python -m ...` вместо `.venv/bin/python -m ...`.

Полный запуск включает сравнение четырёх моделей и занимает несколько минут.
Быстрый вариант без сравнения: `.venv/bin/python -m src.pipeline --fast`.

Ожидаемый вывод в конце:

```text
Loaded 284807 rows from data/raw/creditcard.csv
...
Saved reports to reports/
```

После запуска в `reports/` появятся `model_comparison.csv`, `metrics.csv`, `confusion_matrix.csv`,
`best_extra_threshold_metrics.csv`, `feature_importances.csv`, `correlation_with_class.csv`,
`pr_curve.png` и `threshold_curve.png`.

## Как устроен пайплайн

1. Чтение `data/raw/creditcard.csv`.
2. Разбиение на train и test (80/20, `stratify`).
3. Масштабирование `Time` и `Amount` (`RobustScaler`, обучается только на train).
4. Балансировка классов `SMOTE` только на обучающей выборке.
5. Сравнение моделей: LogisticRegression, RandomForest, ExtraTrees, GradientBoosting.
6. Финальная модель ExtraTrees с гиперпараметрами из `RandomizedSearchCV` (поиск выполнен в ноутбуке, в пайплайне параметры зафиксированы).
7. Подбор порога по максимуму F1 и сохранение метрик и графиков в `reports/`.

Исследовательская часть (первичный анализ, корреляции, выбросы) находится в
[notebooks/01_antifraud_models.ipynb](notebooks/01_antifraud_models.ipynb).

## Структура репозитория

```text
AntifraudML/
├── README.md
├── LICENSE
├── requirements.txt
├── data/          описание данных; сырой CSV в data/raw/ не коммитится
├── src/           код пайплайна (src/pipeline.py)
├── notebooks/     исследовательский ноутбук
├── reports/       метрики, таблицы и графики
└── tests/         проверка основного сценария
```

## Ограничения

- Порог по максимуму F1 подобран на тестовой выборке, поэтому оценка оптимистична; для честной оценки порог нужно выбирать на валидационной выборке.
- В ноутбуке `RandomizedSearchCV` запускается на данных после SMOTE, поэтому значение CV ROC-AUC (около 1,0) завышено синтетическими объектами в валидационных фолдах; ориентируйтесь на метрики на тесте.
- Подбор порога под стоимость ошибок не выполнялся.
- Прогноз модели не заменяет решение оператора: подозрительные транзакции нужно проверять вручную.
- Признаки V1-V28 анонимизированы (PCA), результаты нельзя напрямую переносить на данные другого банка.

## Лицензия и обратная связь

Код распространяется под лицензией [MIT](LICENSE). Условия использования данных указаны на странице датасета в Kaggle.
Вопросы и ошибки: вкладка [Issues](https://github.com/lyaunbaeva/AntifraudML/issues).
