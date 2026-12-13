# Shanghai Telecom Hackathon — Единый ML-проект (части 1–5)

Воспроизводимый командный ML-проект анализа и прогнозирования активности мобильной сети на основе шестимесячного журнала подключений **Shanghai Telecom** (июнь–ноябрь 2014 года, 6,95 млн сессий, 3 042 точки подключения, 9 739 пользователей).

Подробный интеграционный аудит всех пяти частей, найденных проблем, исправлений и результатов тестирования приведён в [reports/INTEGRATION_AUDIT.md](reports/INTEGRATION_AUDIT.md).

---

## 1. Постановка задачи

В рамках единого воспроизводимого пайплайна и общей подготовленной базы данных решаются пять связанных задач анализа телеком-сессий в строго причинном (ретроспективном, без утечек из будущего) режиме `START/END`:

1. **Прогноз длительности пользовательской сессии** в момент её начала (`src/duration.py`), включая квантильные интервалы `P10–P90` с конформной калибровкой (CQR) и мониторинг дрейфа.
2. **Прогноз следующей базовой станции (точки подключения)** пользователя (`src/next_tower.py`) — двухэтапная схема генерации кандидатов и переранжирования (`top-5`).
3. **Оценка и прогнозирование загруженности базовых станций** (`src/load.py`) — точный интеграл одновременных сессий по 15-минутным окнам и прогноз на горизонты 15 и 60 минут.
4. **Кластеризация профилей пользователей и обнаружение аномальных перемещений** (`src/clustering.py`, `src/anomalies.py`) — 28-дневные причинные профили (`KMeans`) и детекция нетипичных переходов (`baseline`-правило + `Isolation Forest`).
5. **Анализ простоев (длительной неактивности) базовых станций, прогноз их длительности и предупреждения** (`src/downtime.py`) — сценарии раннего предупреждения (`early`) и подтверждения после 15 минут тишины (`post15`), оценка остатка длительности и интерактивная карта рисков.

---

## 2. Описание данных и схема разбиения

- **Исходный источник:** архив `Shanghai-Telcome-Six-Months-DataSet.zip` (12 полумесячных Excel-файлов, `6 952 921` исходная строка).
- **Очистка (`src/prepare_data.py`):** удалены `2 044` полных дубликата; проверены пропуски `user_id`/времени и отрицательные длительности (`0` строк); пересчитана `duration_sec = end_ts - start_ts` в часовом поясе `Asia/Shanghai`.
- **Итоговая таблица `data/sessions.parquet`:** `6 950 877` сессий, `9 739` уникальных пользователей, `3 042` базовых станции (`data/towers.parquet`, все 3 042 встречаются уже в июне). У `715 984` сессий (`10,30%`) отсутствуют координаты (`has_location = False`) — они сохраняются для задач длительности и покрытия сети, но не привязываются к конкретной станции.
- **Карта покрытия (`data/coverage_15min.parquet`, `17 568` 15-минутных интервалов):** алгоритмически выявлены `93` интервала вероятного сбоя журнала (`suspected_data_gap`: `2014-10-11 23:45` – `2014-10-12 23:00`) и `12` интервалов правого краевого усечения архива (`right_truncated_edge`: `2014-11-30 21:00–23:59`).
- **Единое хронологическое разбиение (`configs/default.yaml`):**
  - `train`: `2014-06-01` … `2014-10-01` (июнь используется как warmup-окно для исторических статистик и графов);
  - `validation`: `2014-10-01` … `2014-11-01` (для частей 1 и 2 дополнительно разделена на `val_es / tuning` `1–15 окт` и `val_select` `16–31 окт`);
  - `test` (holdout): `2014-11-01` … `2014-12-01` — используется исключительно для финальной оценки.

---

## 3. Архитектура решения

```text
Shanghai-Telcome-Six-Months-DataSet.zip (локально, вне Git)
        │
        ▼  python -m src.prepare_data (выполняется однократно)
data/sessions.parquet · data/towers.parquet · data/coverage_15min.parquet
        │
        ├──► Часть 1: src/duration.py   ──► results_duration/   (прогноз длительности + P10/P50/P90 + мониторинг)
        ├──► Часть 2: src/next_tower.py ──► results_next_tower/ (кандидаты + CatBoostRanker top-5)
        ├──► Часть 3: src/load.py       ──► results_load/       (15-мин нагрузка + прогноз 15/60 мин)
        │                                          │
        │                                          ▼
        │                             Часть 5: src/downtime.py  ──► results_downtime/ (эпизоды, алерты, карта рисков)
        ├──► Часть 4a: src/clustering.py──► results_clustering/ (28-дневные профили KMeans, K=4)
        └──► Часть 4b: src/anomalies.py ──► results_anomalies/  (правила + Isolation Forest)
                                                   │
                                                   ▼
                  src/pipeline.py агрегирует сводный metrics.csv без изменения results_duration/metrics.csv
```

Ключевые архитектурные принципы:
- **Единая подготовка данных:** `src/prepare_data.py` запускается один раз; `src/pipeline.py` переиспользует существующий `data/sessions.parquet` без повторного пересчёта.
- **Изоляция артефактов и защита хэшей:** каждый модуль пишет собственный `metrics.csv` и `run_manifest.json`; `results_duration/metrics.csv` защищён SHA-256 манифестом части 1 и не перезаписывается другими модулями; сводный файл формируется в корневом `metrics.csv` (или `<out-dir>/metrics.csv` при изолированном прогоне).
- **Независимый и сквозной запуск:** любая часть запускается как самостоятельный CLI-модуль (`python -m src.<module>`) или выборочно/целиком через `python -m src.pipeline --tasks ...`.

---

## 4. Описание пяти частей, методов и моделей

### Часть 1. Подготовка данных и прогноз длительности сессии (`src/prepare_data.py`, `src/duration.py`)
- **Признаки:** строго причинные event-time признаки в Numba-ядре (`s_j < s_cur`, `e_j < s_cur`, `open_sessions_now`, `prev_start_still_open`, EWMA, окна `1h/3h/24h`) и мультимасштабные дневные окна (`7d/28d`).
- **Модели:** `Global median`, shrinkage-baseline (`user_hour 28d`), `CatBoost log`, `CatBoost MAE` (2,2 млн строк), двухэтапная **`Two-stage Long/Short`** (классификатор длинного режима `≥ 9 000 с` + эксперты) и квантильная `CatBoost MultiQuantile (P10/P50/P90) + CQR`.
- **Подробнее:** [reports/AUDIT_PART1.md](reports/AUDIT_PART1.md), `Data_Preparation.ipynb`, `Session_Duration.ipynb`.

### Часть 2. Прогноз следующей базовой станции (`src/next_tower.py`)
- **Подход:** генерация до 30 кандидатов из 8 причинных источников (текущая станция, личный топ, личные переходы, глобальный Markov, популярность слота, глобальный топ, гео-соседи через `cKDTree`, недавние посещения) + переранжирование `CatBoostRanker` (`QueryRMSE`, 400 итераций).
- **Инварианты:** неизвестные координаты не склеиваются (`A → unknown → B` исключается), `max_gap_hours = 48`, подмешивание цели (`train_include_target`) применяется строго в режиме обучения и никогда в `eval`.

### Часть 3. Оценка и прогнозирование нагрузки базовых станций (`src/load.py`, `src/load_eval.py`)
- **Определение нагрузки:** строго различаются `mean_concurrent_sessions` (интеграл одновременно активных сессий за 15 мин / 900 с), `session_starts` (число подключений, включая нулевые), `unique_active_users` и `max_concurrent_sessions`.
- **Причинность:** к моменту `t` используются только закрытые окна до `t` (вклад активной сессии до `t` не зависит от будущего `END`), графы `geo5`/`geo10`/`flow` заморожены по июню.
- **Модели:** простые лаги (`last`, `day`, `week`) vs `CatBoost MAE` на горизонтах `15 мин` (`h=1`) и `60 мин` (`h=4`, окно `45–60 мин`).
- **Подробнее:** [README_TASK_3.md](README_TASK_3.md), [reports/load/RESULTS.md](reports/load/RESULTS.md), `Tower_Load.ipynb`.

### Часть 4. Кластеризация пользователей и обнаружение аномалий (`src/clustering.py`, `src/anomalies.py`)
- **Кластеризация:** 28-дневные причинные профили (`start_ts < as_of` для счётчиков, `end_ts < as_of` для длительностей; `log1p` + `RobustScaler` + `KMeans`, `K=4`, `n_init=50`), обучение на срезах 1 июля / 1 августа / 1 сентября, применение на `as_of_ts = 2014-10-01` (`7 015` активных в окне пользователей: `5 043` кластеризованы, `1 972` помечены `-1` как `insufficient_history`).
- **Аномалии перемещений:** переходы между последовательными валидными сессиями (без склейки через сбой 11–12 окт, `gap ≤ 48 ч`), строго причинные накопленные `transition_rarity` и `hour_rarity`, `dist_km` (Haversine), `gap_sec`, `is_moved` (`dist_km > 1 км`). Сравнение одномерного квантильного `baseline`-правила (пороги по октябрю) и `Isolation Forest` (бюджет 1% алертов на октябре) на синтетических (4 класса) и наблюдаемых данных.
- **Подробнее:** `Clustering_dev.ipynb`, `Anomalies_dev.ipynb`, [reports/clustering/run_manifest.json](reports/clustering/run_manifest.json), [reports/anomalies/run_manifest.json](reports/anomalies/run_manifest.json).

### Часть 5. Анализ простоев, прогноз длительности и предупреждения (`src/downtime*.py`)
- **Определение простоя:** непрерывная последовательность `observed_nominal` 15-минутных окон с `mean_concurrent_sessions == 0` и `session_starts == 0`; пропуски покрытия и границы разрывают эпизоды с явным левым/правым цензурированием (`1 417 870` эпизодов за 6 месяцев, из них `7 874` цензурированы).
- **Сценарии:** `early` (активное последнее окно, цель — начало паузы `≥ 60 мин` в `[t, t+60 мин)`) и `post15` (после первых 15 мин тишины, цель — длительность `≥ 60 мин` и прогноз остатка в минутах).
- **Модели:** сезонный baseline, `CatBoostClassifier` (`calendar` / `history` / `neighbors`), для регрессии — групповая медиана, Каплан–Мейер (с учётом правого цензурирования) и `CatBoost MAE`. Подбор порога и подавление повторов (cooldown) выполняются строго на октябре.
- **Подробнее:** [README_TASK_5.md](README_TASK_5.md), [reports/downtime/risk_map.html](reports/downtime/risk_map.html), [reports/downtime/Shanghai_Telecom.pdf](reports/downtime/Shanghai_Telecom.pdf), `Downtime.ipynb`.

---

## 5. Сводная таблица реальных результатов (ноябрьский holdout, полный датасет)

| Часть | Задача / сценарий | Baseline (метод → метрика) | Лучшая модель → метрика | Изменение vs baseline | Источник |
|---|---|---|---|---|---|
| **1** | Длительность сессии (`test`, `n=1 105 935`) | `user_hour 28d`: MAE `1 917,91 с` (`Global median`: `2 185,24 с`) | **`Two-stage Long/Short`**: MAE **`1 609,32 с`**, MedAE `614,00 с`, RMSE `2 835,02 с` | **−16,09%** MAE (−26,35% vs Global) | [results_duration/metrics.csv](results_duration/metrics.csv) |
| **1** | Интервалы `P10–P90` (`test`) | Номинальное покрытие `80,0%` | `CatBoost MultiQuantile + CQR`: покрытие **`78,98%`**, ширина `5 301 с` | 0 алертов мониторинга за 30 дн. ноября | [results_duration/duration_quantile_metrics.csv](results_duration/duration_quantile_metrics.csv) |
| **2** | Следующая станция (`test`, `all`, `n=904 493`) | `markov`: Hit@1 `0,6023`, Hit@3 `0,7304`, Hit@5 `0,7781` | **`CatBoostRanker`**: Hit@1 **`0,6612`**, Hit@3 **`0,8344`**, Hit@5 **`0,8747`** (`cand_recall 0,9352`) | **+9,66 п.п.** Hit@5 (+10,40 п.п. Hit@3) | [results_next_tower/next_tower_metrics.csv](results_next_tower/next_tower_metrics.csv)¹ |
| **2** | Следующая станция (`changed`, смена вышки) | `current_tower` Hit@5 `0,0116`; `markov` Hit@5 `0,3713` | **`CatBoostRanker`**: Hit@3 **`0,5190`**, Hit@5 **`0,6359`** | **+26,46 п.п.** Hit@5 vs Markov | [results_next_tower/next_tower_metrics.csv](results_next_tower/next_tower_metrics.csv)¹ |
| **3** | Нагрузка, горизонт `15 мин` (`n=8 724 456`) | `last`: MAE `0,08824`, WAPE `29,98%` | **`CatBoost both`**: MAE **`0,08395`**, RMSE `0,27645`, WAPE **`28,52%`** | **−4,86%** MAE | [reports/load/metrics.csv](reports/load/metrics.csv) |
| **3** | Нагрузка, горизонт `60 мин` (`n=8 715 330`) | `last`: MAE `0,20021`, WAPE `67,99%` | **`CatBoost geo5`**: MAE **`0,18501`**, RMSE `0,49201`, WAPE **`62,83%`** | **−7,59%** MAE | [reports/load/metrics.csv](reports/load/metrics.csv) |
| **4a** | Кластеризация (`K=4`, train `17 769` проф., `as_of=1 окт` `7 015` польз.) | Без разбиения / перебор `K=2..8` | **`KMeans (K=4)`**: Silhouette **`0,2719`**, Davies–Bouldin **`1,2551`** (`5 043` кластер., `1 972` искл.)² | Устойчивая структура из 4 сегментов | [reports/clustering/metrics.csv](reports/clustering/metrics.csv) |
| **4b** | Аномалии, синтетика (`test`, `n=726 471`) | `rule` (квантили окт): Precision `0,1746`, Recall **`0,7500`**, AP `0,1335` | **`Isolation Forest`** (бюджет 1%): Precision **`0,2685`**, Recall `0,3438`, AP **`0,1750`**² | **+0,0415** AP, **+9,38 п.п.** Precision | [reports/anomalies/metrics.csv](reports/anomalies/metrics.csv) |
| **4b** | Аномалии, реальные (`test`, `n=726 471`) | `rule`: alert rate `3,58%` (`26 014` алертов) | `Isolation Forest`: alert rate **`0,95%`** (`6 878` алертов; пересечение `5 727`)² | Калибровка удержана в бюджете 1% | [reports/anomalies/run_manifest.json](reports/anomalies/run_manifest.json) |
| **5** | Простои `early` (`n=1 927 403`, `136 502` эп.) | `seasonal`: AP `0,3353`, event F1 `0,4491`, FP/tower-day `2,357` | **`CatBoost history`** (`thr=0,40`): AP **`0,5351`**, event F1 **`0,6336`** (`P=56,7%`, `R=71,8%`), FP/d **`0,823`** | **+0,1998** AP, **−65,1%** ложных/день | [reports/downtime/metrics.csv](reports/downtime/metrics.csv) |
| **5** | Простои `post15` (`n=217 586`, `136 651` эп.) | `seasonal`: AP `0,7037`, event F1 `0,7704`, FP/tower-day `0,844` | **`CatBoost history`** (`thr=0,40`): AP **`0,7958`**, event F1 **`0,7799`** (`P=67,0%`, `R=93,2%`), FP/d **`0,689`** | **+0,0921** AP, **−18,4%** ложных/день | [reports/downtime/metrics.csv](reports/downtime/metrics.csv) |
| **5** | Остаток простоя (`post15`, `215 672` полн. эп.) | `KM`: MAE `277,49 мин`, MedAE **`60,00 мин`** | **`CatBoost MAE`**: MAE **`267,00 мин`**, P90 AE **`578,92 мин`**, MedAE `67,56 мин` | **−3,78%** MAE (уступает по MedAE) | [reports/downtime/metrics.csv](reports/downtime/metrics.csv) |

> ¹ **Примечание по части 2 (`mrr@5`):** в `results_next_tower/next_tower_metrics.csv` значения `hit@1/3/5` и `candidate_recall` валидны, но сохранённый `mrr@5` был рассчитан до исправления отступа в `_acc_add` (коммит `e732733`), поэтому учитывал позиции > 5 (`MRR@30`). В актуальном коде `src/next_tower.py` ошибка исправлена и проверена автотестом и smoke-прогоном; для обновления `mrr@5` на полном датасете требуется перепрогон `python -m src.next_tower --config configs/default.yaml` (~55–80 мин на CPU).
>
> ² **Примечание по части 4:** метрики в `reports/clustering/` и `reports/anomalies/` получены после интеграционного аудита и исправления двух методологических ошибок на полном датасете (6,95 млн сессий): исключения пятницы из `weekend_share` (`dt.weekday() >= 6` в Polars) и устранения временной утечки `user_total` + расчёта непрерывного AP для Isolation Forest.

**Кластеры пользователей (`as_of_ts = 2014-10-01`, `7 015` пользователей в 28-дневном окне, после исправления `weekend_share`):**

| Кластер | Пользователей | Доля | Мед. сессий | Мед. длит., мин | Доля выходных (Сб–Вс) | Профиль сегмента |
|---|---:|---:|---:|---:|---:|---|
| **C0** | 1 031 | 14,7% | 127 | 66,4 | 26,3% | Длинные сессии (`long_share = 31%`, стационарный профиль) |
| **C1** | 1 273 | 18,1% | 21 | 4,4 | 13,2% | Низкая будничная активность (фоновый сегмент) |
| **C2** | 2 386 | 34,0% | 295 | 11,9 | 27,3% | Высокая мобильная активность (`12,8` сессий/день, `23` вышки) |
| **C3** | 353 | 5,0% | 11 | 4,6 | 75,0% | Активность преимущественно в выходные (Сб–Вс) |
| **-1** | 1 972 | 28,1% | 2 | 3,6 | 0,0% | Недостаточно истории (`< 4` сессий за 28 дней) |

---

## 6. Установка окружения

Рекомендуется **Python 3.11–3.13** (проверено на Python 3.13.5 Windows и Python 3.12 Linux).

```bash
pip install -r requirements.txt
```

> Дополнительно сохранён `requirements-load.txt` с точными версиями пакетов для воспроизведения частей 3 и 5 на Linux CPU.

Поместите исходный архив `Shanghai-Telcome-Six-Months-DataSet.zip` в корень репозитория (в Git исходный архив, большие `.parquet`, бинарные `.cbm`/`.pkl` модели и временные каталоги не включаются).

---

## 7. Команды запуска

### Однократная подготовка общих данных
```bash
python -m src.prepare_data --config configs/default.yaml
```

### Запуск отдельных частей
```bash
# Часть 1: прогноз длительности сессии, квантили P10-P90, мониторинг и автосверка
python -m src.duration --config configs/default.yaml

# Часть 2: прогноз следующей базовой станции (~55-80 мин на полном датасете CPU)
python -m src.next_tower --config configs/default.yaml

# Часть 3: 15-минутная нагрузка и прогноз на 15/60 мин (~4-5 мин, ~3 ГБ RAM)
python -m src.load --config configs/default.yaml

# Часть 4a: кластеризация пользователей (~6-8 с)
python -m src.clustering --config configs/default.yaml

# Часть 4b: обнаружение аномальных перемещений (~35-45 с)
python -m src.anomalies --config configs/default.yaml

# Часть 5: простои и предупреждения (требует results_load/tower_load.parquet, ~40 с)
python -m src.downtime --config configs/default.yaml

# Дополнительно: автономный HTML-отчёт части 1
python -m src.build_report --out Participant1_Report.html
```

### Полный запуск всего пайплайна и выборочный запуск этапов
```bash
# Полный последовательный запуск всех 5 частей (6 модулей) с агрегацией в корневой metrics.csv
python -m src.pipeline --config configs/default.yaml

# Выборочный запуск подмножества этапов
python -m src.pipeline --config configs/default.yaml --tasks clustering,anomalies
```

### Быстрый сквозной smoke-тест всех 5 частей (300 пользователей, ~3 мин)
```bash
python -m src.pipeline --config configs/load_smoke.yaml --sessions data/sample_sessions.parquet --out-dir results_smoke
```

### Тестирование
```bash
# Все автотесты проекта (61 тест: модульные + интеграционные + сверка SHA-256 манифестов)
pytest -v tests/
```

---

## 8. Ограничения решения и условия использования данных

- **Наблюдаемые сессии ≠ телеметрия сети:** журнал фиксирует только интернет-сессии пользователей; длительная неактивность базовой станции (`downtime`) не доказывает техническую аварию оборудования, а может отражать низкий спрос (особенно ночью и на редких станциях).
- **Ретроспективная модель доставки:** предполагается немедленная доступность событий `START`/`END`; реальная задержка доставки логов в биллинге не моделируется.
- **Ограничения отдельных моделей:** при экстремальных всплесках нагрузки выше `P95` простое последнее значение точнее CatBoost MAE; в задаче простоев медиана опережения `early` равна 0 мин (39,9% верных сигналов опережают начало паузы), а регрессия остатка имеет смещение `−167 мин` из-за тяжёлого хвоста и исключения незавершённых эпизодов; в задаче аномалий отсутствуют реальные метки инцидентов, а многомерный класс 4 синтетики не выявляется текущими алгоритмами.
- **Лицензия и цитирование:** данные Shanghai Telecom предназначены исключительно для образовательного и некоммерческого использования; публикация исходного архива и деанонимизация пользователей запрещены. Обязательные ссылки ([Shanghai Telecom Dataset](https://wangshangguang.github.io/telecom_dataset/)):
  1. Y. Li, A. Zhou, X. Ma, S. Wang, *Profit-aware Edge Server Placement*, IEEE Internet of Things Journal, 2022.
  2. Y. Guo, S. Wang, A. Zhou, J. Xu, J. Yuan, C.-H. Hsu, *User Allocation-aware Edge Cloud Placement in Mobile Edge Computing*, Software: Practice and Experience, 2020.
  3. S. Wang, Y. Guo, N. Zhang, P. Yang, A. Zhou, X. Shen, *Delay-aware Microservice Coordination in Mobile Edge Computing: A Reinforcement Learning Approach*, IEEE Transactions on Mobile Computing, 2021.

---

## 9. Структура репозитория

```text
MTS/
├── configs/
│   ├── default.yaml                # Единая конфигурация всех 5 частей (даты, пороги, гиперпараметры, seed)
│   └── load_smoke.yaml             # Облегчённый конфиг для сквозного smoke-теста
├── data/
│   ├── data_manifest.json          # SHA-256 и метаданные подготовленных таблиц (Parquet — вне Git)
│   └── data_quality.json           # Отчёт очистки и 17 инвариантных проверок
├── src/
│   ├── prepare_data.py             # Общая подготовка данных (sessions, towers, coverage_15min, sample)
│   ├── duration.py                 # Часть 1: прогноз длительности, квантили + CQR, мониторинг
│   ├── next_tower.py               # Часть 2: кандидаты и CatBoostRanker следующей базовой станции
│   ├── load.py / load_eval.py / load_plot.py  # Часть 3: 15-мин нагрузка и прогнозы 15/60 мин
│   ├── clustering.py               # Часть 4a: 28-дневные профили и KMeans-кластеризация
│   ├── anomalies.py                # Часть 4b: детекция аномальных перемещений (rule + Isolation Forest)
│   ├── downtime.py / downtime_data.py / downtime_scores.py / downtime_eval.py / downtime_demo.py
│   │                               # Часть 5: эпизоды простоев, алерты, регрессия остатка, карта рисков
│   ├── risk_template.html          # Шаблон автономной карты рисков (часть 5)
│   ├── pipeline.py                 # Единая точка входа всех 5 частей (поддержка --tasks и изоляции)
│   └── build_report.py             # Генератор HTML-отчёта части 1
├── tests/
│   ├── test_pipeline.py            # Автотесты подготовки данных и части 1 (10 тестов)
│   ├── test_next_tower.py          # Автотесты части 2 (7 тестов)
│   ├── test_load.py                # Автотесты части 3 (9 тестов)
│   ├── test_clustering.py          # Автотесты части 4a (5 тестов)
│   ├── test_anomalies.py           # Автотесты части 4b (8 тестов)
│   ├── test_downtime.py            # Автотесты части 5 (14 тестов)
│   └── test_integration.py         # Интеграционные и регрессионные тесты (8 тестов)
├── results_duration/               # Отчётные CSV/JSON-метрики и SHA-256 манифест части 1
├── results_next_tower/             # Метрики и манифест полного прогона части 2
├── reports/
│   ├── INTEGRATION_AUDIT.md        # Полный итоговый интеграционный аудит проекта
│   ├── AUDIT_PART1.md              # Технический аудит части 1
│   ├── load/                       # Результаты, метрики, манифест и графики части 3
│   ├── clustering/                 # Метрики и манифест полного прогона части 4a
│   ├── anomalies/                  # Метрики и манифест полного прогона части 4b
│   └── downtime/                   # Метрики, манифест, график, карта рисков и презентация (PDF)
├── *.ipynb                         # 7 исследовательских и отчётных ноутбуков по всем частям
├── README_TASK_3.md                # Детальная методика части 3
├── README_TASK_5.md                # Детальная методика части 5
├── requirements.txt                # Единый список зависимостей проекта
├── requirements-load.txt           # Зафиксированный снимок зависимостей частей 3 и 5 (Linux)
├── .gitattributes                  # Сохранение переводов строк для SHA-256 артефактов
└── .gitignore                      # Исключения больших данных, моделей и временных каталогов
```
