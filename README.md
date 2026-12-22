# БПМО - Итоговое ДЗ 5: ML-процесс от мониторинга до A/B теста

Полный воспроизводимый production-подобный пайплайн автоматического переобучения ML-модели на реальных данных **Bank Marketing (OpenML 1461, 45 211 строк)**:

1. **Этап 1 (Apache Airflow 2.10.4 DAG)** - ежедневный мониторинг data drift (`PSI`, `KS-test`, сдвиг средних/медиан) с условным ветвлением: при отсутствии дрейфа переобучение пропускается (`skip_retraining`), при `PSI > 0.20` запускается retraining.
2. **Этап 2 (PyCaret 3.3.2 AutoML + MLflow 2.16.2)** - автоматический прогон `setup(log_experiment='mlflow') -> compare_models -> tune_model -> finalize_model -> save_model` по 8 семействам алгоритмов со stratified 5-fold CV.
3. **Этап 3 (MLflow Model Registry API)** - автоматическая регистрация модели через `MlflowClient` с проверкой Staging Gate против текущего `@production`, назначением алиасов и стадий (`@staging` / `Staging`, `@production` / `Production`, `@archived` / `Archived`).
4. **Этап 4 (Flask 3.1.3 A/B router)** - API-сервис, загружающий обе версии моделей напрямую из MLflow Registry, динамически меняющий долю трафика (`POST /split`: sticky weighted `70/30` и `50/50` через `user_id % 2`) и логирующий каждый запрос (версия, фичи, prediction, proba, latency_ms, y_true) одновременно в SQLite и CSV.
5. **Этап 5 (Анализ логов A/B теста и автопромоушен)** - расчет ML-метрик (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix), статистической значимости (Welch t-test, chi-square, two-proportion z-test, bootstrap 95% CI), бизнес-KPI (конверсия, вовлеченность, чистая выручка на 1 000 клиентов, ROI) и автоматический промоушен победителя в `@production`.

## Дизайн данных (без утечки и синтетической разметки)

- Датасет: `bank-marketing` (`OpenML 1461`, 45 211 записей, целевой класс `y=1` - оформление депозита, общая доля 11.70%).
- Удалена колонка `duration` (длительность звонка неизвестна до его совершения - классическая утечка целевой переменной).
- Удалена колонка `month`, чтобы модели опирались на характеристики клиентов и каналов, а не на календарь.
- Разделение выполнено по реальному временному сдвигу кампаний (без модификации меток):
  - `train_ref.csv` (4 500 строк, май-авг): обучение baseline-модели A (`LogisticRegression`), доля `y=1` = 9.09%.
  - `current_clean.csv` (1 500 строк, май-авг, без пересечений): отрицательный тест Airflow DAG (`skip_retraining`).
  - `current_drifted.csv` (4 500 строк, сен-апр): реальный сдвиг распределения и конверсии (`y=1` = 19.16%, +10.07 п.п.).
  - `ab_test.csv` (2 000 строк, сен-апр, строго отложены): невиденный ни моделью A, ни моделью B поток для Stage 4 Flask A/B.

## Фактические результаты сквозного прогона

### Этап 1. Мониторинг data drift (порог PSI = 0.20)

| Выборка | Max PSI | Сработавшие признаки | Сдвиг `y=1` | Решение Airflow DAG |
| --- | --- | --- | --- | --- |
| `current_clean.csv` (2026-12-21) | `0.0082` | нет (0) | 9.09% -> 8.60% (-0.49 п.п.) | `skip_retraining` (SUCCESS) |
| `current_drifted.csv` (2026-12-22) | `1.4552` | `contact` (1.455), `previous` (0.383), `poutcome` (0.383), `pdays` (0.369), `day` (0.335), `campaign` (0.223) | 9.09% -> 19.16% (+10.07 п.п.) | `run_pycaret_automl_and_register` (SUCCESS) |

### Этапы 2-3. PyCaret AutoML и MLflow Model Registry

- Модель A (`v1`, `LogisticRegression`, `@production` -> `@archived`): `ref_val` AUC = `0.7188`, `drifted` AUC = `0.6786`, holdout F1 = `0.2740`.
- PyCaret `compare_models()` проверил 8 алгоритмов (`lr`, `dt`, `rf`, `et`, `gbc`, `ada`, `lightgbm`, `xgboost`). Топ-3 по CV F1: `LGBMClassifier` (`0.3536`), `AdaBoostClassifier` (`0.3497`), `DecisionTreeClassifier` (`0.3494`).
- После `tune_model(optimize='F1', n_iter=12)` и `finalize_model` кандидат **`LGBMClassifier` (`v2`)** показал holdout F1 = **`0.4057`** (ROC-AUC = `0.7281`), прирост к `v1` **`+0.1317` F1** -> Staging Gate пройден, модель зарегистрирована как `@staging`.

### Этап 4. Flask A/B роутер (2 000 реальных HTTP-запросов)

| Фаза | Режим сплита | Цель A/B | Факт A/B | Средняя задержка A / B |
| --- | --- | --- | --- | --- |
| `phase1_70_30_canary` (N=1000) | Sticky weighted SHA-256 | 70% / 30% | 688 / 312 (68.8% / 31.2%) | 6.44 ms / 42.64 ms |
| `phase2_50_50_mod2` (N=1000) | `user_id % 2` | 50% / 50% | 500 / 500 (50.0% / 50.0%) | 6.58 ms / 42.32 ms |

### Этап 5. Сравнение A vs B, статистика и бизнес-решение

| Метрика | Модель A (`v1`, LogReg, N=1188) | Модель B (`v2`, LightGBM, N=812) | Delta (B - A) | Стат-значимость |
| --- | --- | --- | --- | --- |
| Accuracy | `0.8274` | `0.8313` | `+0.0038` | chi2 p = `0.8701` (ns) |
| Precision (конверсия контактов) | `0.6667` | `0.5490` | `-0.1177` | компромисс охвата |
| Recall (захват депозитов) | `0.1938` | `0.3810` | `+0.1871` | z-test p = `0.00007` |
| F1-score | `0.3003` | `0.4498` | `+0.1495` | bootstrap p = `0.0080`, 95% CI `[+0.036; +0.252]` |
| ROC-AUC | `0.6631` | `0.7488` | `+0.0857` | bootstrap p = `0.0060`, 95% CI `[+0.022; +0.148]` |
| Net Revenue / 1 000 клиентов (EUR) | `3 611.11` | `6 391.63` | `+2 780.52` | Welch t-test p = `0.0126` |
| ROI кампании | `4.33x` | `3.39x` | `-0.94x` | рост абсолютной прибыли за счет 2x захвата TP |
| Latency p50 / p95 (ms) | `5.65 / 10.89` | `40.03 / 58.79` | `+34.38` p50 | в пределах онлайн-SLA, но заметно выше (t-test p < 1e-16) |

Допущения экономики (`configs/config.yaml`): доход с 1 открытого депозита `120 EUR`, стоимость 1 контакта `15 EUR`, порог `0.50`.
Проверка множественных сравнений (Bonferroni x4): `p_z_recall = 0.0003` и `p_boot_F1 = 0.032` остаются значимыми при `alpha = 0.05`.

**Вердикт:** **`GO_PROMOTE_TO_PRODUCTION`**. Через `MlflowClient` версия **`v2` (`LGBMClassifier`)** автоматически переведена в `@production` (`Production`), а **`v1` (`LogisticRegression`)** - в `@archived` (`Archived`).

## Структура репозитория

```text
05-bpmo-dz5/
├── configs/config.yaml          # Пороги дрейфа, параметры PyCaret, A/B и бизнес-экономики
├── dags/drift_retrain_dag.py    # Apache Airflow DAG с ветвлением по PSI
├── src/
│   ├── config.py                # Загрузка config.yaml + .env
│   ├── data.py                  # Загрузка OpenML 1461 и честное временное разбиение
│   ├── drift.py                 # PSI + KS-test + сдвиги средних/медиан
│   ├── train_baseline.py        # Обучение и регистрация baseline Model A (v1)
│   ├── automl_retrain.py        # Stage 2-3: PyCaret AutoML -> MLflow -> Staging
│   ├── registry.py              # Stage 3: обертка над MlflowClient API
│   ├── app.py                   # Stage 4: Flask A/B роутер (SQLite + CSV логи)
│   ├── simulate_traffic.py      # Прогон 2 000 реальных HTTP-запросов (70/30 + 50/50)
│   ├── analyze_ab.py            # Stage 5: ML + stat tests + business KPI + promotion
│   ├── run_pipeline.py          # Упрощенный E2E-запуск без демона Airflow
│   ├── generate_figures.py      # Генерация 7 графиков в reports/figures/
│   └── build_presentation.py    # Сборка презентации (10 слайдов PPTX + PDF)
├── tests/test_pipeline.py       # pytest-тесты (дрейф, роутинг, Flask, логирование)
├── reports/
│   ├── Vidyakin_Nikolay_BPMO_DZ5_Retrain_Pipeline.pptx
│   ├── Vidyakin_Nikolay_BPMO_DZ5_Retrain_Pipeline.pdf
│   ├── figures/                 # 7 PNG-графиков и пруфов
│   ├── airflow_dag_test_*.log   # Реальные логи airflow dags test (clean и drifted)
│   └── *.json / *.csv           # JSON/CSV артефакты всех 5 этапов
├── Dockerfile                   # Образ MLflow + Flask A/B router
├── Dockerfile.airflow           # Образ Airflow 2.10.4 + изолированный /opt/airflow/ml-venv
├── docker-compose.yml           # MLflow (5050, mlflow_store/) + Flask A/B (5005) + Airflow (8085)
├── .env.example
└── pyproject.toml
```

## Воспроизведение

Важный нюанс совместимости:

- **PyCaret 3.3.2** требует Python `>=3.9,<3.12` и **`mlflow>=2.14,<2.17`** (в MLflow 2.18+ удален метод `.copy()` у стека запусков `_active_run_stack`, из-за чего падает внутренний `mlflow_logger.py` в PyCaret). Также зафиксирован `sqlalchemy>=2.0,<2.1`.
- **Apache Airflow 2.10.4** изолирован в отдельном `.venv-airflow`, чтобы избежать конфликта версий Flask/SQLAlchemy/Werkzeug с PyCaret.

```bash
# 1. Основное окружение ML (Python 3.11)
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .

# 2. Изолированное окружение Apache Airflow
uv venv --python 3.11 .venv-airflow
uv pip install --python .venv-airflow/bin/python "apache-airflow==2.10.4" \
  --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.4/constraints-3.11.txt"

# 3. Тесты
.venv/bin/pytest -q

# 4. Запуск полного цикла через CLI (MLflow на :5050, Flask на :5005)
.venv/bin/python -m src.run_pipeline
# либо полный прогон через Docker Compose (порты 5050, 5005, 8085):
# docker compose up --build
```

Проверка реальных прогонов Airflow DAG:

```bash
export AIRFLOW_HOME="$PWD/airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES="False"
.venv-airflow/bin/airflow db migrate

# Без дрейфа (ожидается skip_retraining)
.venv-airflow/bin/airflow dags test drift_retrain_dag 2026-12-21 \
  --conf '{"current_dataset": "data/current_clean.csv", "label": "clean"}'

# С дрейфом (ожидается PyCaret AutoML -> MLflow Staging)
.venv-airflow/bin/airflow dags test drift_retrain_dag 2026-12-22 \
  --conf '{"current_dataset": "data/current_drifted.csv", "label": "drifted"}'
```

## Примечания по безопасности

- Никаких секретов, токенов и паролей в репозитории нет; параметры переопределяются через `.env` (образец в `.env.example`).
- Runtime-директории (`data/`, `models/`, `logs/`, `mlruns/`, `mlflow.db`, `airflow_home/`, `.venv/`, `.venv-airflow/`) исключены через `.gitignore`.
