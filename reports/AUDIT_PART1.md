# Технический аудит первой части проекта Shanghai Telecom Hackathon

**Объект аудита:** локальный каталог `C:\Users\demya\projects\hak_MTS`  
**Дата аудита:** 7 декабря 2026 года  
**Аудируемая область:** первая часть ТЗ — задачи Участника 1 (подготовка общих таблиц данных для команды и прогноз длительности интернет-сессии на момент её начала), а также общие инженерные контракты и готовность рабочего дерева к отправке в Git.

---

## 1. Итоговый вердикт

| Вопрос | Вердикт | Краткое обоснование |
|---|---|---|
| **1. Соответствует ли первая часть ТЗ?** | **ДА (с одной средовой оговоркой)** | Все обязательные требования Участника 1 и общие контракты подготовки/валидации/отчётности (`sessions.parquet`, `towers.parquet`, `data_quality.json`, `sample_sessions.parquet`, baselines vs CatBoost/Two-stage, P2-квантили, `duration_predictions.parquet`, `metrics.csv`, `src/prepare_data.py`, `src/duration.py`, `src/pipeline.py`, `configs/default.yaml`, `requirements.txt`, `pytest` 10/10, 3 ссылки источника) **подтверждены запуском**. Все 6 выявленных дефектов причинности и кода исправлены и перепроверены. **Оговорка:** ТЗ (раздел 7) указывает целевую версию `Python 3.11`, локальная проверка проведена в среде `Python 3.13.5` (совместимый синтаксис 3.11+ соблюдён, но прямой прогон в интерпретаторе 3.11 не выполнялся). |
| **2. Готов ли репозиторий к `push` прямо сейчас?** | **НЕТ (1 организационный блокер Git)** | Рабочее дерево приведено в порядок (`.gitignore` создан, кэши и временные каталоги удалены, секреты и PII отсутствуют, чистая копия проверена запуском). **Блокер:** каталог `C:\Users\demya\projects\hak_MTS` **не инициализирован как самостоятельный Git-репозиторий** (`.git` внутри каталога отсутствует; `git` поднимается к постороннему `.git` в домашней папке `C:\Users\demya`, ветка `feature/lidar-b001`, без коммитов и без `remote`). Перед `push` владельцу необходимо выполнить `git init`, настроить `remote`, проверить список индексируемых файлов и сделать первый коммит. |

---

## 2. Область проверки, редакция ТЗ, исходное состояние и окружение

### 2.1. Актуальное ТЗ и расхождения редакций
- **Актуальный документ ТЗ:** `C:\Users\demya\Downloads\Telecom_Hackathon_Report_and_TZ.html` — **Редакция 2 от 4 декабря 2026 года** (файл `Telecom_Hackathon_Report_and_TZ (1).html` имеет идентичный размер 60 221 байт).
- **Границы первой части ТЗ:** разделы **1** (данные и термины), **2** (лицензионные ограничения и 3 обязательные ссылки), **3** (роль Участника 1 и передача данных команде), **4** (правила подготовки, временное разбиение, сравнение с baseline, режим `START/END`, различение нуля и потери наблюдения), **5 — Участник 1** (подготовка, прогноз длительности, P0/P1/P2), **7** (структура `src/`, `configs/default.yaml`, запуск CLI, тесты, README), **8** (единый протокол `metrics.csv`, доп. тесты на отсутствие утечки `END`).
- **Зафиксированные расхождения с ранними черновиками в `Downloads`:**
  - `TZ_Telecom_Hackathon.md` (03.12.2026, 11 536 байт) — ранняя редакция 1 без обзора научных аналогов, без единого формата `metrics.csv`, без детализации P0/P1/P2.
  - `TZ_Telecom_Hackathon(1).md` (04.12.2026 22:37, 14 283 байта) — промежуточная версия с переработанными заданиями участников, но без раздела 2 (научные аналоги/ссылки) и без раздела 8 (единый протокол `metrics.csv` и расширенные тесты).
  - При аудите приоритет отдан актуальной **Редакции 2** (`Telecom_Hackathon_Report_and_TZ.html`).

### 2.2. Исходное состояние Git (до изменений)
- `Test-Path C:\Users\demya\projects\hak_MTS\.git` → **`False`** (каталог **не является** самостоятельным Git-репозиторием).
- `git rev-parse --show-toplevel` (выполненный из `hak_MTS`) → `C:/Users/demya` (родительский домашний каталог пользователя).
- `git status --short --branch` → `## No commits yet on feature/lidar-b001` (весь домашний каталог отображается как untracked).
- `git rev-parse HEAD` → `fatal: ambiguous argument 'HEAD'` (коммитов нет).
- `git remote -v` → пусто (`remote` не настроен).
- Пользовательские изменения и родительский `.git` в `C:\Users\demya` **не затрагивались**, `remote` по догадке не создавался.

### 2.3. Окружение проверки и ограничения
- **ОС / железо:** Windows 10 (`10.0.19045-SP0`), 8 логических ядер CPU.
- **Python и ключевые библиотеки:** Python `3.13.5` (Anaconda), `polars 1.42.1`, `pandas 2.2.3`, `pyarrow`, `python-calamine`, `numpy 2.1.3`, `scipy 1.18.0`, `matplotlib 3.10.0`, `catboost 1.2.10`, `numba 0.61.0`, `PyYAML 6.0.3`, `pytest 8.3.4`, `nbformat 5.10.4`, `nbclient 0.10.2`.
- **Ограничения:**
  1. Проверка выполнена на `Python 3.13.5` (в локальной среде интерпретатор `Python 3.11` отсутствует).
  2. Модули участников 2–5 (`next_tower.py`, `load.py`, `clustering.py`, `anomalies.py`, `downtime.py`) в репозитории отсутствуют — вне границ части 1 ТЗ; `src/pipeline.py` корректно отрабатывает часть 1 и явно сообщает статус ожидаемых модулей команды.

---

## 3. Матрица соответствия требованиям первой части ТЗ

| Пункт ТЗ | Требуемый результат | Файл и функция | Способ проверки | Фактический результат | Статус |
|---|---|---|---|---|---|
| **Раздел 4.1** | Таблица `sessions.parquet` с полями `session_id, user_id, tower_id, start_ts, end_ts, duration_sec, lat, lon, has_location, source_file` и `towers.parquet` (`tower_id, lat, lon`); при пропуске координат `tower_id = null` | `src/prepare_data.py::clean_and_prepare`, `run_prepare_data` | Запуск `prepare_data`, проверка схемы, `pytest` (`test_prepare_data_rules_and_split_boundaries`) | 6 950 877 строк, 3 042 точки, все обязательные поля присутствуют, 17/17 инвариантных проверок `true`, `has_location == tower_id.is_not_null()` | **подтверждено запуском** |
| **Раздел 3, 6** | Небольшая выборка для пробного запуска команды | `src/prepare_data.py::run_prepare_data` | Запуск `prepare_data` + smoke-test через `src.pipeline` | Созданы `data/sample_sessions.parquet` (300 пользователей, 199 906 строк за 6 мес.) и `data/sample_towers.parquet` (2 006 точек) | **подтверждено запуском** |
| **Раздел 4.2** | Разбиение по времени: июнь–сентябрь (`train`), октябрь (`validation`), ноябрь (`test`); исключение незавершённых на границе целей | `src/prepare_data.py::clean_and_prepare`, `src/duration.py::run_duration` | Инварианты `eligible_*_no_future_target`, аудит Case 5.1, `pytest` | Исключено: 621 строка на границе сен→окт, 723 на окт→ноя, **665** на границе `val_es` (15→16 окт, исправлено в аудите) | **подтверждено запуском** |
| **Раздел 4.3** | Сравнение модели с простым прогнозом на одних примерах, счётчики исключений по причинам, сегменты новых пользователей/точек и доля без координат | `src/duration.py::run_duration` | Запуск на 6,95 млн, независимый пересчёт по `duration_predictions.parquet` | `duration_exclusions.csv`, `duration_metrics.csv`, `duration_segments.csv` (14 сегментов, включая cold/unseen user, cold/rare/unseen tower, missing coords, Near 3h) | **подтверждено запуском** |
| **Раздел 4.4** | Режим `START/END`: признаки хронологически без будущего `END`, подгонка словарей/порогов на train/val до ноября | `src/duration.py::_event_time_kernel`, `compute_daily_rolling_features`, `run_duration` | Эксперименты 5.1–5.7, `pytest` (`test_no_future_end_or_event_leakage_including_predictions`, `test_case_55_...`) | Побитовая неизменность признаков и прогнозов CatBoost при мутации будущего `END` и внутрибинных событий `10:06–10:14`; ноябрь не участвовал в обучении, выборе модели и калибровке | **подтверждено запуском** |
| **Раздел 4.5** | Различать ноль и потерю наблюдения; проверка полноты журнала по времени | `src/prepare_data.py::build_coverage_15min`, `Shanghai_Telecom_EDA.ipynb` (раздел 7.1) | Полная часовая сетка (`4 392` ч) и 15-мин сетка (`17 568` окон) | Алгоритмически (по медиане train) выделен сбой `2014-10-11 23:45 — 2014-10-12 23:00` (93 окна); в EDA подтверждены 6 пустых часов 12 окт и 0 пустых часов вне 12 окт | **подтверждено запуском** |
| **Раздел 5 (Уч. 1, подготовка)** | Единая схема, часовой пояс `Asia/Shanghai`, разбор дублей/пропусков/нулевых/отрицательных длительностей/переходов через полночь/пересечений, `data_quality.json` | `src/prepare_data.py::clean_and_prepare` | Запуск `prepare_data`, аудит `data/data_quality.json` | 2 044 дубля удалено, 0 отриц., 99 152 нулевых, 129 607 через полночь, 715 984 без координат, 995 916 перекрытий, 73 675 сдвиг −1 дн., 7 459 отложенных (`<-1` дн.) | **подтверждено запуском** |
| **Раздел 5 (Уч. 1, P0/P1/P2)** | P0: сглаженные медианы global/user/user-hour + выбор окна `7/28d` на окт; P1: CatBoost `log` vs `MAE` + доп. признаки + децили/cold start; P2: квантили P10/P50/P90, pinball loss и покрытие; `duration_predictions.parquet` | `src/duration.py::run_duration` | Полный запуск (`results_audit_full` → `results_duration`), независимый пересчёт | Победитель на `val_select`: `Two-stage Long/Short` (`MAE = 1 609,32 с`, `−16,09%` vs baseline); `CatBoost MultiQuantile + CQR`: покрытие `78,98%`, ширина `5 301 с`; `duration_predictions.parquet` содержит обязательные поля + квантили | **подтверждено запуском** |
| **Раздел 2 (лицензия)** | 3 обязательные ссылки на публикации источника в README; отсутствие сырого архива и PII/траекторий в Git | `README.md`, `.gitignore`, `Participant1_Report.html` | Автоскан PII (0 совпадений из 50 `user_id`), проверка текста README и `.gitignore` | Все 3 публикации (Li 2022, Guo 2020, Wang 2021) в `README.md` и `Participant1_Report.html`; ZIP/Parquet/CBM в `.gitignore`; 0 PII в демо-материалах | **проверено по коду** |
| **Раздел 7 (инженерия)** | Python 3.11 + зависимости, `configs/default.yaml`, `src/prepare_data.py`, `src/duration.py`, `src/pipeline.py`, автономный запуск, smoke-test и тесты | `configs/default.yaml`, `requirements.txt`, `src/*.py`, `tests/test_pipeline.py` | Запуск всех CLI-команд, `pytest`, проверка чистой копии | Все модули части 1 работают; `pytest` **10/10 passed**; чистая копия прошла smoke-test; **оговорка:** среда `Python 3.13.5`, модули участников 2–5 ещё не реализованы | **подтверждено запуском** (с оговоркой по Python 3.11) |
| **Раздел 8 (протокол)** | Единый `metrics.csv` (`task, split, scenario, model, metric, value, n_evaluable, n_total, seed, train_seconds, inference_seconds`), тест на отсутствие утечки `END` | `src/duration.py::upsert_metrics_csv`, `tests/test_pipeline.py` | `pytest` (`test_metrics_csv_upsert_preserves_other_tasks`, `test_no_future_...`), проверка схемы `results_duration/metrics.csv` | Схема 100% соответствует ТЗ; добавлен безопасный upsert по `task`; автотест утечки `END` пройден | **подтверждено запуском** |

---

## 4. Карта проекта

### 4.1. Файлы, предлагаемые к отправке в Git

| Относительный путь | Назначение | Кто запускает / читает | Входы | Выходы |
|---|---|---|---|---|
| `.gitignore` | Исключение больших данных, моделей, кэшей и секретов из Git | Git / вся команда | — | Правила фильтрации рабочего дерева |
| `README.md` | Инструкция установки, воспроизведения, метрики и 3 обязательные ссылки источника | Проверяющие и вся команда | — | Документация |
| `requirements.txt` | Зафиксированный список Python-зависимостей | Вся команда при настройке окружения | — | Установка пакетов (`pip install -r requirements.txt`) |
| `configs/default.yaml` | Единая конфигурация дат, порогов покрытия, окон, гиперпараметров и `seed` | `src/prepare_data.py`, `src/duration.py`, `src/pipeline.py`, ноутбуки | — | Параметры всех стадий |
| `src/__init__.py` | Инициализация Python-пакета `src` | Python (`python -m src.*`) | — | — |
| `src/prepare_data.py` | Конвертация архива, очистка, справочник точек, 15-мин/дневное покрытие, 17 проверок, выборка команды | Участник 1 / `src/pipeline.py` / `Data_Preparation.ipynb` | `configs/default.yaml`, `Shanghai-Telcome-Six-Months-DataSet.zip` или `telecom_parquet/*.parquet` | `data/sessions.parquet`, `towers.parquet`, `coverage_15min.parquet`, `coverage_calendar.parquet`, `sample_sessions.parquet`, `sample_towers.parquet`, `data_quality.json`, `data_manifest.json` |
| `src/duration.py` | Event-time + daily признаки, baselines, `CatBoost log`/`MAE`, `Two-stage Long/Short`, `MultiQuantile + CQR`, мониторинг, автосверка | Участник 1 / `src/pipeline.py` / `Session_Duration.ipynb` | `configs/default.yaml`, `data/sessions.parquet`, `data/data_quality.json` | `results_duration/*.cbm`, `duration_predictions.parquet`, `*.csv`, `*.json`, `run_manifest.json` |
| `src/pipeline.py` | Общая точка входа пайплайна (ТЗ, раздел 7) | Вся команда / проверяющие | `configs/default.yaml`, опционально `--sessions`, `--out-dir` | Запуск `prepare_data` (при необходимости) + `duration`, статус модулей команды |
| `src/build_report.py` | Генератор автономного HTML-отчёта с графиками | Участник 1 / презентация | `data/*.parquet`, `data/*.json`, `results_duration/*` | `Participant1_Report.html` |
| `tests/test_pipeline.py` | 10 автотестов очистки, причинности, отсутствия утечек, upsert `metrics.csv` и манифеста | `pytest` / CI / команда | `configs/default.yaml`, синтетические фикстуры, `results_duration/run_manifest.json` | Отчёт `pytest` |
| `Shanghai_Telecom_EDA.ipynb` | Разведочный анализ полного архива + раздел 7.1 (полная почасовая сетка, отложенные записи, правый край) | Команда / проверяющие | `telecom_parquet/*.parquet` или ZIP | Графики и выводы EDA |
| `Data_Preparation.ipynb` | Интерактивный отчёт подготовки данных (вызывает `src.prepare_data`) | Участник 1 / команда | `configs/default.yaml`, `src/prepare_data.py` | Таблицы `data/*` и графики качества/покрытия |
| `Session_Duration.ipynb` | Интерактивный отчёт моделирования, кривых обучения, CQR и мониторинга | Участник 1 / проверяющие | `configs/default.yaml`, `results_duration/*`, `src/duration.py` | Графики, таблицы, автосверка `verify_duration_artifacts` |
| `Participant1_Report.html` | Автономный HTML-отчёт с 9 встроенными графиками (1,26 МБ; см. раздел 9 — спорный по размеру для Git) | Проверяющие / защита | Генерируется `src/build_report.py` | Готовый отчёт для браузера/PDF |
| `reports/AUDIT_PART1.md` | Настоящий технический аудит первой части ТЗ | Команда / проверяющие | Результаты аудита | Документ аудита |
| `data/data_quality.json` | Итоговый аудит очистки, 17 проверок, интервалы сбоя и политика правого края (4,5 КиБ) | Все участники / `src/duration.py` | Генерируется `src/prepare_data.py` | JSON-отчёт |
| `data/data_manifest.json` | SHA-256 и метаданные среды для таблиц `data/` (1,5 КиБ) | Автосверка / проверяющие | Генерируется `src/prepare_data.py` | JSON-манифест |
| `results_duration/*.csv` (9 файлов) | Таблицы метрик (`metrics.csv`, `duration_metrics.csv`, `duration_exclusions.csv`, `duration_segments.csv`, `duration_deciles.csv`, `duration_quantile_metrics.csv`, `duration_feature_importance.csv`, `duration_monitoring_daily.csv`, `duration_monitoring_hourly.csv`) | `Session_Duration.ipynb`, `src/build_report.py`, команда | Генерируется `src/duration.py` | CSV-отчёты (суммарно ~48 КиБ) |
| `results_duration/*.json` (4 файла) | `duration_model_config.json`, `cqr_diagnostics.json`, `learning_curves.json`, `run_manifest.json` | `Session_Duration.ipynb`, `verify_duration_artifacts`, `src/build_report.py` | Генерируется `src/duration.py` | JSON-артефакты (суммарно ~451 КиБ) |

### 4.2. Локальные большие данные и модели (исключены из Git через `.gitignore`)

| Шаблон | Назначение и размер | Способ воспроизведения |
|---|---|---|
| `Shanghai-Telcome-Six-Months-DataSet.zip` | Исходный архив 12 Excel-файлов (218,8 МиБ) | Скачивается с [сайта источника](https://wangshangguang.github.io/telecom_dataset/) |
| `telecom_parquet/data_*.parquet` (12 файлов) | Кэш сырых Excel-таблиц (111,0 МиБ) | `python -m src.prepare_data --config configs/default.yaml` |
| `data/*.parquet` (6 файлов) | Очищенные `sessions.parquet` (153,2 МиБ), `towers.parquet`, `coverage_*.parquet`, `sample_*.parquet` | `python -m src.prepare_data --config configs/default.yaml` |
| `results_duration/*.cbm` (6 файлов) | Обученные бинарные модели CatBoost (10,1 МиБ) | `python -m src.pipeline --config configs/default.yaml` |
| `results_duration/duration_predictions.parquet` | Построчные прогнозы за ноябрь (39,5 МиБ, 1 105 935 строк) | `python -m src.pipeline --config configs/default.yaml` |

---

## 5. Последовательность обработки данных и причинность признаков

### 5.1. Сквозной путь одной сессии (от исходного архива до строки прогноза)
1. **Сырой Excel (`Shanghai-Telcome-Six-Months-DataSet.zip`) → `telecom_parquet/*.parquet`:** чтение через `python-calamine`, округление `start_ts`/`end_ts` до секунды, приведение типов.
2. **Хронологическая сборка и очистка (`src/prepare_data.py`):** файлы сортируются хронологически (`chrono_file_key`: `6.1` → `11.16`), назначается `session_id = file_idx * 10_000_000 + source_row`, удаляются полные дубли по 7 исходным полям (2 044 строки), присваивается `Asia/Shanghai`, пересчитывается `duration_sec = end_ts - start_ts`, строится справочник `towers.parquet` (`tower_id` по отсортированным `(lat, lon)`), вычисляются диагностические флаги (`missing_coords`, `zero_duration`, `cross_midnight`, `overlap_prior`, `ambiguous_start`).
3. **Покрытие и разбиение:** `build_coverage_15min` рассчитывает почасовые медианы стартов **строго по `train` (июнь–сентябрь)** и размечает все 17 568 15-минутных окон (`suspected_data_gap`: `2014-10-11 23:45 — 2014-10-12 23:00`, `right_truncated_edge`: `2014-11-30 21:00–23:59`). Назначаются `split`, `label_before_split_end`, `duration_label_eligible` и `duration_label_eligible_excl_edge`.
4. **Построение признаков на момент `START` (`src/duration.py::build_feature_table`):** признаки строятся для **всех** строк `train/validation/test` (`6 949 763` строк) независимо от ретроспективной пригодности метки:

| Группа признаков | Какие события используются | Когда информация доступна | Защита от утечек |
|---|---|---|---|
| **Календарь и точка старта** (`hour`, `weekday`, `is_weekend`, `hour_sin/cos`, `has_location`) | Только текущая строка | В момент `s_cur` (`START`) | Не зависит от `end_ts` |
| **Event-time старты** (`seconds_since_prev_start`, `starts_last_1h/3h/24h`, `same_tower_as_prev_start`, `tower_streak_len`, `time_on_current_tower_sec`) | Старты того же пользователя строго раньше `s_j < s_cur` | До `s_cur` | Одновременные старты (`s_j == s_cur`) сгруппированы и видят одинаковую историю |
| **Event-time завершения и открытые сессии** (`open_sessions_now`, `prev_start_still_open`, `last_completed_duration`, `time_since_last_completed_end`, `prev_was_near_3h/zero`, `mean/median/max_last_3_completed`, `ewma_dur_fast/slow`, `completed_last_24h`, `mean_completed_24h`, `near_3h_rate_24h`) | Только собственные события пользователя: старты `s_j < s_cur` и завершения `e_j < s_cur`; для `prev_start_still_open` — факт `prev_grp_max_e >= s_cur` | В момент `s_cur` в потоке `START/END` | Строгое неравенство `< s_cur`; **не зависит** от статуса 15-мин покрытия других пользователей (исправлено в аудите) |
| **Дневные скользящие окна `7d` и `28d`** (`uc_rate`, `sc_rate`, `tc_rate`, `um/uavg/u10/u90`, `hm/whm`, `tm/tavg`, `u_n3h_rate`, `t_n3h_rate`, `missing_rate`, `gm`, `baseline_user_*`, `baseline_user_hour_*`) | События с `e_j` (или `s_j`) строго в окне `[midnight(day) - W*86400, midnight(day))`, за вычетом уже закрытых интервалов сбоя | В `00:00:00` текущего дня (`<= s_cur`) | Все 15-мин бины до полуночи уже закрыты; `train_fit` начинается с 29 июня (после 28-дн. прогрева) |

5. **Обучение, выбор и прогноз:** обучение на `train_fit` (`2014-06-29 .. 2014-09-30`, `duration_label_eligible=True`), подбор shrinkage/early stopping/`tau` на строгом `val_es` (`2014-10-01 .. 2014-10-15`, **`end_ts < 2014-10-16 00:00`**), выбор победителя и CQR-калибровка на `val_select` (`2014-10-16 .. 2014-10-31`), финальная оценка и экспорт `duration_predictions.parquet` на `test` (`2014-11-01 .. 2014-11-30`).

### 5.2. Результаты обязательных проверок причинности (раздел 5 ТЗ-аудита)

| Кейс проверки | Фактический результат эксперимента | Итог |
|---|---|---|
| **5.1. Сессия 15 окт → 16 окт в `val_es`** | До исправления обнаружено **665 сессий** с `start_ts < 16 окт` и `end_ts >= 16 окт` (например `session_id=100025523`, 21:59→00:59, 10 805 с), попадавших в `val_es` (shrinkage, early stopping, `tau`). **Исправлено:** добавлен фильтр `end_ts < val_select_start` + `assert`. После исправления `m_hour` для 28d изменился (`5→10`), `tau` (`0.475→0.450`). | **дефект подтверждён и исправлен** |
| **5.2. Завершение ровно на границе (`end_ts == split_end` и `e_1 == s_2`)** | На границе split: `end_ts < VAL_START` строго исключает `end_ts == VAL_START`. В event-time: при `e_1 == s_2` строгое `e < s_cur` консервативно считает сессию 1 ещё открытой (`open_sessions_now=1`, `last_completed_duration=NaN`), исключая самопересечение нулевых сессий. | **подтверждено запуском** |
| **5.3. Одновременные старты, перекрытия, холодный пользователь** | Одновременные старты (`s_1 == s_2`) получают идентичные признаки (независимо от порядка строк); `open_sessions_now` совпадает с прямым перебором `s_j < s_i <= e_j`; холодный пользователь получает `uc_rate=0`, `last_completed=NaN` и fallback на `gm`. | **подтверждено запуском** |
| **5.4. Мутация будущего `END` и добавление будущих сессий** | Мутация всех `end_ts >= T` (+5 ч) и добавление новой будущей сессии дают **побитово идентичные** признаки и прогнозы `CatBoost.predict` для всех прошлых сессий (`rtol=0, atol=0`). | **подтверждено запуском** |
| **5.5. Прогноз в `10:05` vs статус покрытия `[10:00, 10:15)`** | До исправления удаление фоновых событий `10:06–10:14` меняло `last_completed_duration` в `10:05` с `600.0` на `NaN` (утечка внутрибинного статуса покрытия). **Исправлено:** из `_event_time_kernel` убрано ретроспективное маскирование `ends_in_gap`. Повторный эксперимент и регрессионный тест `test_case_55_...` подтвердили побитовую неизменность всех признаков в `10:05`. | **дефект подтверждён и исправлен** |
| **5.6. Влияние `duration_label_eligible`** | До исправления `build_feature_table` отсекал `duration_label_eligible=False` до построения признаков (мешая выдаче прогноза при `START` для граничных сессий). На историю признаков `duration_label_eligible` не влиял. **Исправлено:** `build_feature_table` строит признаки для всех строк `train/val/test`, а `duration_label_eligible` применяется только при обучении и расчёте метрик. | **дефект подтверждён и исправлен** |
| **5.7. Точные границы окон `7d` и `24h`** | Проверено синтетическим экспериментом и `test_window_exact_boundaries_7d_and_24h`: daily `7d` = `[t - 7d, t)` (включая `t - 7d`, исключая `t - 7d - 1с` и `t`); event-time `24h` = `[s_cur - 24h, s_cur)` (включая `s_cur - 24h`, исключая `s_cur - 24h - 1с`). | **подтверждено запуском** |
| **5.8. Правое усечение ноября (`full`, `−3ч`, `−6ч`, `−12ч`, `−24ч`)** | Посчитана таблица чувствительности (см. раздел 8.3): MAE меняется в узком коридоре `1 608,25 — 1 611,84 с`, покрытие стабильно `78,98%–78,99%`. Основной сценарий (`Full Nov`, `n=1 105 935`) зафиксирован до оценки, `test_excl_right_edge` (`−3ч`) выводится рядом без выбора по лучшему ноябрьскому MAE. | **подтверждено запуском** |

---

## 6. Реестр дефектов и рисков

| ID | Приоритет | Дефект / риск | Место в коде / файле | Доказательство / условие | Исправление и статус повторной проверки |
|---|---|---|---|---|---|
| **D-01** | **P0 (блокер push)** | Каталог `hak_MTS` не является Git-репозиторием; `git` поднимается к постороннему `.git` в `C:\Users\demya` | Корень `C:\Users\demya\projects\hak_MTS` | `Test-Path .git == False`, `git rev-parse --show-toplevel == C:/Users/demya` | Не инициализирован самовольно по правилам аудита; вынесен в обязательные действия владельца перед `push`. **Статус: открыт (блокер push).** |
| **D-02** | **P0** | В `val_es` (1–15 окт) попадали 665 сессий, закончившихся 16 октября (`end_ts >= val_select_start`) | `src/duration.py::run_duration` | Эксперимент 5.1: 665 строк в `sessions.parquet` пересекают `2014-10-16 00:00` | Добавлен строгий фильтр `end_ts < val_select_start` + `assert`, сохранено поле `val_es_excluded_cross_oct15_16: 665`. **Статус: исправлено, подтверждено полным прогоном.** |
| **D-03** | **P0** | Утечка будущего статуса 15-мин покрытия `[10:00, 10:15)` в `event-time` признаки прогноза в `10:05` | `src/duration.py::_event_time_kernel`, `compute_event_time_features` | Эксперимент 5.5: мутация событий `10:06–10:14` меняла `last_completed_duration` в `10:05` с `600.0` на `NaN` | Убрано ретроспективное маскирование `ends_in_gap` из `_event_time_kernel`; добавлен регрессионный тест `test_case_55_...`. **Статус: исправлено, подтверждено `pytest` и полным прогоном.** |
| **D-04** | **P1** | `build_feature_table` фильтровал `duration_label_eligible` до построения признаков, блокируя прогноз при `START` для граничных сессий | `src/duration.py::build_feature_table` | Проверка кода и кейса 5.6 | Признаки строятся для всех строк `train/val/test` (`only_eligible=False`), фильтр метки применяется только на обучении и оценке. **Статус: исправлено, подтверждено запуском.** |
| **D-05** | **P1** | При `quantiles.train_limit = null` квантильная модель молча брала `X_tr` (подвыборку `catboost.train_limit`), а не полный `train_fit` | `src/duration.py::run_duration` | Проверка кода (ветка `else: X_qtr = X_tr`) | Исправлено на `to_matrix(train_fit)`. **Статус: исправлено, проверено по коду.** |
| **D-06** | **P1** | Зашитый параметр `MultiQuantile:alpha=0.1,0.5,0.9` в коде и `verify_duration_artifacts`; CQR использовал линейную интерполяцию квантиля вместо точной порядковой статистики | `src/duration.py::run_duration`, `verify_duration_artifacts` | Проверка кода (игнорирование `cfg['duration']['quantiles']['alphas']`) | `loss_function` формируется из конфига, `quantiles_alphas` сохраняется в `duration_model_config.json`, в CQR применён `method="higher"`. **Статус: исправлено, подтверждено запуском.** |
| **D-07** | **P1** | `metrics.csv` полностью перезаписывался, стирая метрики других модулей команды при общем файле | `src/duration.py::run_duration` | `long_df.write_csv(metrics_path)` | Добавлен атомарный `upsert_metrics_csv` по `task` + тест `test_metrics_csv_upsert_preserves_other_tasks`. **Статус: исправлено, подтверждено `pytest`.** |
| **D-08** | **P1** | Отсутствовали `src/pipeline.py`, `requirements.txt`, `.gitignore`, а в `run_manifest.json` попадал абсолютный путь профиля Windows (`C:\Users\demya\...`) | Корень проекта, `src/duration.py`, `src/prepare_data.py` | Скан чистой копии выявил `Windows profile path hits: ['results_duration/run_manifest.json']` | Созданы `src/pipeline.py`, `requirements.txt`, `.gitignore`; пути в манифестах переведены в относительный POSIX-формат. **Статус: исправлено, подтверждено сканом и запуском чистой копии.** |
| **R-01** | **P2 (риск)** | Точечный прогноз (`Two-stage Long/Short`) и интервал (`MultiQuantile + CQR`) строятся разными моделями — на 1,57% строк `predicted_duration_sec` выходит за `[P10, P90]` | `results_duration/duration_predictions.parquet` | Независимый аудит: `17 363` из `1 105 935` строк (`1,57%`) | Не является ошибкой при раздельном точечном и квантильном моделировании; явно задокументировано в `README.md`, `Session_Duration.ipynb` и отчёте. |
| **R-02** | **P2 (риск)** | Локальная среда использует `Python 3.13.5`, тогда как ТЗ (раздел 7) упоминает `Python 3.11` | Окружение запуска | `sys.version == 3.13.5` | Код совместим с `Python 3.11+` (`from __future__ import annotations`, `zoneinfo`), но желательна финальная проверка в чистом `venv` на `3.11`. |

---

## 7. Реальные результаты прогонов

| Проверка | Точная команда | Длительность | Код возврата | Фактический результат |
|---|---|---:|---:|---|
| **Подготовка данных** | `python -m src.prepare_data --config configs/default.yaml` | 9,9 с | `0` | `sessions=6 950 877`, `towers=3 042`, `sample_sessions=199 906`, `17/17` проверок `true`, побитово детерминированный SHA-256 `sessions.parquet` |
| **Автотесты (до очистки кэшей)** | `pytest -v tests/test_pipeline.py` | 7,2 с | `0` | **10 passed, 0 warnings** (включая Case 5.5, утечку `END` + прогнозы, upsert `metrics.csv`, SHA-256 манифеста) |
| **Сквозной smoke-test** | `python -m src.pipeline --config configs/default.yaml --sessions data/sample_sessions.parquet --out-dir results_audit_smoke` | 90 с (84,4 с расчёт) | `0` | `n_test=33 948`, победитель `Two-stage Long/Short` (`MAE=1 569,33 с`, `−13,56%` vs baseline), CQR активировался (`+10,43 с`), 19/19 SHA-256 OK |
| **Полный пост-фикс запуск (отдельный каталог)** | `python -m src.pipeline --config configs/default.yaml --out-dir results_audit_full` | 40 мин 1 с (2 393,7 с) | `0` | `n_test=1 105 935`, `val_es_excluded_cross_oct15_16=665`, победитель `Two-stage Long/Short` (`MAE=1 609,32 с`, `−16,09%` vs baseline), 19/19 SHA-256 OK |
| **Проверка чистой копии (только файлы для Git, без `data/` и `results_duration/`)** | `pytest -v tests/test_pipeline.py` + `python -m src.pipeline --config configs/default.yaml --sessions inputs/sample_sessions.parquet --out-dir results_clean_smoke` | 32,3 с + 263,5 с | `0` / `0` | **10/10 passed**; выходная папка создана с нуля, записано 20 валидных файлов, автосверка 19/19 OK; **0 секретов**, **0 Windows-путей** (после фикса манифеста) |
| **Выполнение ноутбуков с чистого ядра** | `nbclient` (`Data_Preparation.ipynb`, `Session_Duration.ipynb`, `Shanghai_Telecom_EDA.ipynb`) + `python -m src.build_report --out Participant1_Report.html` | ~55 с | `0` | Все 3 ноутбука выполнены с чистого ядра без ошибок (`0` error outputs), `Participant1_Report.html` пересобран |

---

## 8. Таблица метрик, сравнение «до/после» и независимый пересчёт

### 8.1. Сравнение метрик до и после исправлений причинности (`val_es` 15→16 окт и Case 5.5)

| Модель | Период / сценарий | `n` | До исправлений MAE, с | После исправлений MAE, с | После MedAE, с | После RMSE, с | Независимый пересчёт по parquet |
|---|---|---:|---:|---:|---:|---:|---|
| `Global median` | `val_select` (16–31 окт) | 576 120 | 2 090,61 | 2 090,61 | 694,00 | 3 652,75 | — |
| `user_hour 28d` (baseline) | `val_select` (16–31 окт) | 576 120 | 1 820,52 | 1 822,51 | 740,11 | 3 052,10 | — |
| `CatBoost log` | `val_select` (16–31 окт) | 576 120 | 1 625,55 | 1 625,76 | 552,56 | 2 884,35 | — |
| `CatBoost MAE` | `val_select` (16–31 окт) | 576 120 | 1 532,57 | 1 532,60 | 593,92 | 2 688,73 | — |
| **`Two-stage Long/Short`** | `val_select` (16–31 окт) | 576 120 | 1 511,27 | **1 511,58** | 549,53 | 2 733,56 | — |
| `Global median` | `test` (полный ноябрь) | 1 105 935 | 2 185,24 | 2 185,24 | 699,00 | 3 737,21 | — |
| `user_hour 28d` (baseline) | `test` (полный ноябрь) | 1 105 935 | 1 917,80 | 1 917,91 | 836,87 | 3 135,02 | — |
| `CatBoost log` | `test` (полный ноябрь) | 1 105 935 | 1 719,28 | 1 720,44 | 600,18 | 2 995,74 | — |
| `CatBoost MAE` | `test` (полный ноябрь) | 1 105 935 | 1 629,88 | 1 629,19 | 665,49 | 2 784,29 | — |
| **`Two-stage Long/Short` (финал)** | `test` (полный ноябрь) | 1 105 935 | 1 609,55 | **1 609,32** | **614,00** | 2 835,02 | **MAE=1 609,3223, MedAE=614,0044, RMSE=2 835,0205** (Δ < 10⁻¹²) |
| **`Two-stage Long/Short`** | `test_excl_right_edge` (−3ч) | 1 102 259 | 1 611,96 | **1 611,73** | 614,67 | 2 838,54 | **MAE=1 611,7321** (Δ < 10⁻¹²) |
| **`Two-stage Long/Short`** | `test` · сегмент `Near 3h` | 53 090 | 4 136,96 | **4 027,87** | 2 600,27 | 5 812,46 | Выигрыш **−38,73%** vs baseline (`6 573,46 с`) |

### 8.2. Независимая проверка интервалов P10–P90 и параметров CQR (`test`, `n = 1 105 935`)
- **Точечный прогноз (`predicted_duration_sec`):** `Two-stage Long/Short` (`override_mae`, `tau = 0,450`).
- **Интервал (`p10_sec`, `p50_sec`, `p90_sec`):** `CatBoost MultiQuantile + CQR (conservative)`, `alphas = [0.1, 0.5, 0.9]`.
- **Проверка целостности `duration_predictions.parquet`:** `1 105 935` строк, `1 105 935` уникальных `session_id` (точное совпадение множества с `sessions.parquet` `split=='test' & duration_label_eligible`), все значения конечны, минимальное значение `0.0`, монотонность `P10 <= P50 <= P90` выполняется для **100%** строк.
- **Независимый пересчёт квантилей на `test`:** `coverage_P10_P90 = 0.789845` (`78,98%`), `mean_width_sec = 5 301,03 с`, `pinball_P10 = 229,56`, `pinball_P50 = 822,12`, `pinball_P90 = 498,42` — расхождение с `duration_quantile_metrics.csv` равно `0` (`< 10⁻¹²`).
- **Объяснение нулевого эффекта CQR (`raw_delta = 0,00 с`):** на калибровочной выборке `val_select` (`n = 576 120`, уровень порядковой статистики `ceil((n+1)*0.8)/n = 0.800002`, `method="higher"`) сырое покрытие уже составило **80,22% >= 80%**. Квантили неконформности `s = max(q10 − y, y − q90)`: `q50 = −287,19 с`, `q75 = −12,46 с`, `q79 = −0,87 с`, **`q80 = 0,00 с`**, `q81 = +2,00 с`. Из-за отсечения `q10 >= 0` и нулевых/коротких сессий 80-й квантиль попадает в точечную массу нуля. При отрицательной поправке (если бы `q80 < 0`) `signed CQR` допускает сужение границ с защитой монотонности `clip(q10 - delta, 0, q50)`, а `conservative CQR` применяет `max(0, delta)`. На меньшей выборке smoke-теста (`val_select` покрытие 77,42%) CQR штатно сработал с `delta = +10,43 с`.

### 8.3. Чувствительность метрик к правому усечению конца ноября (пост-фикс `Two-stage Long/Short`)

| Сценарий (отсечение конца 30 ноября) | `n` | Исключено строк | Факт среднее, с | MAE, с | MedianAE, с | RMSE, с | Покрытие P10–P90 | Ширина, с |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Полный ноябрь (`−0ч`) | 1 105 935 | 0 | 2 409,37 | 1 609,32 | 614,00 | 2 835,02 | 78,98% | 5 301,0 |
| Без последних 3 часов (`−3ч`) | 1 102 259 | 3 676 | 2 413,81 | 1 611,73 | 614,67 | 2 838,54 | 78,99% | 5 307,2 |
| Без последних 6 часов (`−6ч`) | 1 096 977 | 8 958 | 2 414,67 | 1 611,84 | 614,48 | 2 839,10 | 78,99% | 5 307,2 |
| Без последних 12 часов (`−12ч`) | 1 085 447 | 20 488 | 2 413,47 | 1 609,70 | 613,67 | 2 836,28 | 78,99% | 5 302,0 |
| Без последних 24 часов (`−24ч`) | 1 072 202 | 33 733 | 2 409,26 | 1 608,25 | 613,43 | 2 833,73 | 78,99% | 5 297,5 |

---

## 9. Перечни изменённых, добавленных, удалённых, исключённых и спорных файлов

### 9.1. Изменённые файлы
- `src/duration.py` — исправлены дефекты D-02..D-08 (строгий `val_es`, чистый `_event_time_kernel` без Case 5.5, `build_feature_table` для всех строк `train/val/test`, `quantiles.train_limit=null`, `alphas` из конфига + CQR `method="higher"`, `upsert_metrics_csv`, относительные POSIX-пути в `run_manifest.json`).
- `src/prepare_data.py` — нормализация `config_path` в POSIX-формат в `data_manifest.json`.
- `tests/test_pipeline.py` — расширен с 7 до 10 тестов (регрессионные тесты Case 5.5, границы окон `7d/24h`, `e_1 == s_2`, `upsert_metrics_csv`).
- `README.md` — обновлены команды запуска, описание `src/pipeline.py` и `requirements.txt`, пост-фикс метрики и пояснение разделения точечной/интервальной моделей.
- `Data_Preparation.ipynb`, `Session_Duration.ipynb`, `Shanghai_Telecom_EDA.ipynb` — перевыполнены с чистого ядра и синхронизированы с пост-фикс артефактами.
- `Participant1_Report.html` — пересобран из пост-фикс артефактов.
- `results_duration/*` — обновлены проверенными результатами пост-фикс прогона (`results_audit_full`).

### 9.2. Добавленные файлы
- `.gitignore` — правила исключения больших данных, моделей, кэшей и секретов.
- `requirements.txt` — зависимости проекта.
- `src/pipeline.py` — общая точка входа по разделу 7 ТЗ.
- `reports/AUDIT_PART1.md` — настоящий отчёт аудита.

### 9.3. Удалённые воспроизводимые временные файлы и кэши
- `results_audit_smoke/` и `results_audit_full/` — временные каталоги проверочных запусков аудита (удалены после сверки и переноса подтверждённых результатов в `results_duration/`).
- `.pytest_cache/`, `src/__pycache__/`, `tests/__pycache__/` — воспроизводимые кэши Python/Numba/Pytest (очищены перед финальным снимком дерева).

### 9.4. Исключённые из Git (сохранены локально)
- `Shanghai-Telcome-Six-Months-DataSet.zip` (218,8 МиБ), `telecom_parquet/*.parquet` (111,0 МиБ), `data/*.parquet` (158,3 МиБ), `results_duration/*.cbm` (10,1 МиБ), `results_duration/duration_predictions.parquet` (39,5 МиБ) — исключены через `.gitignore` согласно разделу 7 ТЗ («Большие данные и модели хранить вне Git»).

### 9.5. Спорные файлы (на решение владельца перед `git add`)
- `Participant1_Report.html` (1,26 МБ) и три ноутбука (`Shanghai_Telecom_EDA.ipynb` 0,95 МБ, `Session_Duration.ipynb` 0,78 МБ, `Data_Preparation.ipynb` 0,22 МБ) содержат встроенные base64-графики, а `results_duration/learning_curves.json` занимает 439 КиБ. **Основание оставить:** ТЗ (раздел 7) требует, чтобы по Git-ссылке открывались «код, README, отчёт с графиками и таблицей метрик»; суммарный размер всех предлагаемых к коммиту файлов составляет **~4 МБ** (вполне комфортно для Git), но если команда решит вынести HTML-отчёт в GitHub Releases, достаточно добавить `Participant1_Report.html` в `.gitignore`.

---

## 10. Открытые вопросы, блокеры и точные команды перед `push`

### Оставшиеся действия владельца перед `push`
1. **Инициализировать самостоятельный Git-репозиторий** внутри `C:\Users\demya\projects\hak_MTS` (чтобы отвязаться от родительского `.git` в `C:\Users\demya`!):
   ```bash
   cd C:\Users\demya\projects\hak_MTS
   git init -b main
   git status --short --branch
   ```
2. **Убедиться, что `.gitignore` отсёк все архивы/Parquet/CBM**, проверить список файлов и выполнить `git diff --check` после индексации:
   ```bash
   git add .
   git status --short
   git diff --cached --check
   ```
3. **Подключить согласованный командный `remote`**, зафиксировать коммит и отправить ветку:
   ```bash
   git remote add origin <URL_ВАШЕГО_РЕПОЗИТОРИЯ>
   git commit -m "Part 1: data preparation, causal duration pipeline, tests, and audit"
   git push -u origin main
   ```
4. *(Рекомендуется)* Перепроверить установку `requirements.txt` и `pytest` в чистом окружении **Python 3.11** (целевая версия из раздела 7 ТЗ).
5. *(Командная интеграция)* Подключить модули участников 2–5 (`next_tower.py`, `load.py`, `clustering.py`, `anomalies.py`, `downtime.py`) в `src/pipeline.py` и согласовать общий путь `paths.metrics_csv` (например, `results/metrics.csv` в корне — `src/duration.py` уже поддерживает безопасный `upsert` по полю `task`).
