# Shanghai Telecom Hackathon — Единый ML-проект (части 1–5)

Воспроизводимый командный ML-проект анализа и прогнозирования активности мобильной сети на основе шестимесячного журнала подключений **Shanghai Telecom** (июнь–ноябрь 2014 года, 6,95 млн сессий, 3 042 точки подключения, 9 739 пользователей).

Подробный интеграционный аудит приведён в [reports/INTEGRATION_AUDIT.md](reports/INTEGRATION_AUDIT.md), итоговый строгий аудит (AUD-01–AUD-17) — в [reports/FINAL_STRICT_AUDIT.md](reports/FINAL_STRICT_AUDIT.md), единая сводная таблица метрик — в [reports/FINAL_METRICS.md](reports/FINAL_METRICS.md), а рекомендации по обновлению командной презентации `Jazz_Team_Telecom.pptx` — в [reports/PRESENTATION_UPDATES.md](reports/PRESENTATION_UPDATES.md).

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
- **Подход:** генерация до 30 кандидатов из 8 причинных источников (текущая станция, личный топ, личные переходы, глобальный Markov, популярность слота, глобальный топ, гео-соседи через `cKDTree` строго по каталогу станций обучающей выборки, недавние посещения) + переранжирование `CatBoostRanker` (`QueryRMSE`, 400 итераций).
- **Обучение.** Режим `drop` исключает из обучения запросы, если правильной станции нет среди кандидатов. При оценке они учитываются как промахи. Среди 21 признака есть время с предыдущего известного подключения пользователя.
- **Оценка.** Оба старта должны принадлежать одному временному интервалу, разрыв не превышает 48 часов. Переходы через неизвестную станцию не склеиваются. По умолчанию пересекающиеся сессии исключаются ретроспективно. Для сравнения на всех парах задайте `filter_touches_gap: false`. Время завершения текущей сессии в признаки не входит.
- **Артефакты.** После обучения проверяется совпадение прогнозов до и после загрузки `catboost_ranker.cbm`. Отдельно сохраняются важности признаков, метаданные и метрики.
- **Версии результатов.** В таблице ниже и в сохранённых отчётах части 2 приведён предыдущий прогон (`f589d04`, 904 493 запроса). Ветка `f803c13` с фильтром пересечений оценивала 736 683 запроса. После объединения изменились границы отбора целей и каталог станций. Для получения новых метрик запустите часть 2 по инструкции из раздела 7 и сравните `ranker` с `user_top` на срезе `changed`.
- **Подробнее:** `Next_Tower.ipynb`, [results_next_tower/run_manifest.json](results_next_tower/run_manifest.json), [results_next_tower/model_metadata.json](results_next_tower/model_metadata.json).

### Часть 3. Оценка и прогнозирование нагрузки базовых станций (`src/load.py`, `src/load_eval.py`)
- **Определение нагрузки:** строго различаются `mean_concurrent_sessions` (интеграл одновременно активных сессий за 15 мин / 900 с), `session_starts` (число подключений, включая нулевые), `unique_active_users` и `max_concurrent_sessions`.
- **Причинность:** к моменту `t` используются только закрытые окна до `t` (вклад активной сессии до `t` не зависит от будущего `END`), графы `geo5`/`geo10`/`flow` заморожены по июню.
- **Модели и диагностика:** простые лаги (`last`, `day`, `week`) vs `CatBoost MAE` на горизонтах `15 мин` (`h=1`) и `60 мин` (`h=4`, окно `45–60 мин`). Дополнительно выполнен анализ 5 режимов нагрузки ([reports/load/regime_analysis.csv](reports/load/regime_analysis.csv), [reports/load/regime_comparison.png](reports/load/regime_comparison.png)).
- **Подробнее:** [README_TASK_3.md](README_TASK_3.md), [reports/load/RESULTS.md](reports/load/RESULTS.md), `Tower_Load.ipynb`.

### Часть 4. Кластеризация пользователей и обнаружение аномалий (`src/clustering.py`, `src/anomalies.py`)
- **Кластеризация:** 28-дневные причинные профили (`start_ts < as_of` для счётчиков, `end_ts < as_of` для длительностей; `log1p` + `RobustScaler` + `KMeans`, `K=4`, `n_init=50`), обучение на срезах 1 июля / 1 августа / 1 сентября (`17 769` профилей), holdout-оценка на `as_of_ts = 2014-10-01` (`9 481` известных к 1 окт пользователей: `5 043` кластеризованы, `1 972` — `insufficient_history`, `2 466` — `no_sessions_in_window`; `258` новых пользователей октября–ноября исключены для сохранения причинности).
- **Аномалии перемещений:** переходы между последовательными валидными сессиями (без склейки через сбой 11–12 окт, `gap ≤ 48 ч`), строго причинные накопленные `transition_rarity` и `hour_rarity`, `dist_km` (Haversine), `gap_sec`, `is_moved` (`dist_km > 1 км`). Сопоставимое сравнение непрерывного ECDF tail-surprise скора (`rule`, калибровка на train) и `Isolation Forest` (`n_estimators=100, max_samples=8192`) на нециркулярном доменно-корректном 5-классовом синтетическом бенчмарке (`v2`, 5 seed, бюджеты `0,5% / 1% / 2% / 5%` по октябрю) и на наблюдаемом ноябрьском потоке.
- **Подробнее:** `Clustering_dev.ipynb`, `Anomalies_dev.ipynb`, [reports/clustering/run_manifest.json](reports/clustering/run_manifest.json), [reports/anomalies/run_manifest.json](reports/anomalies/run_manifest.json).

### Часть 5. Анализ простоев, прогноз длительности и предупреждения (`src/downtime*.py`)
- **Определение простоя:** непрерывная последовательность `observed_nominal` 15-минутных окон с `mean_concurrent_sessions == 0` и `session_starts == 0`; пропуски покрытия и границы разрывают эпизоды с явным левым/правым цензурированием (`1 417 870` эпизодов за 6 месяцев, из них `7 874` цензурированы).
- **Сценарии:** `early` (активное последнее окно, цель — начало паузы `≥ 60 мин` в `[t, t+60 мин)`) и `post15` (после первых 15 мин тишины, цель — длительность `≥ 60 мин` и прогноз остатка в минутах). Дополнительно оценены причинные онлайн-бюджеты алертов (`10–250/сутки`, [reports/downtime/budget_analysis.csv](reports/downtime/budget_analysis.csv)) и распределение ошибок регрессии по бакетам длительности ([reports/downtime/regression_error_buckets.csv](reports/downtime/regression_error_buckets.csv)).
- **Модели:** сезонный baseline, `CatBoostClassifier` (`calendar` / `history` / `neighbors`), для регрессии — групповая медиана, Каплан–Мейер (с учётом правого цензурирования) и `CatBoost MAE`. Подбор порога (`0,40`, подтверждён вложенной проверкой `1–15 окт → 16–31 окт`) и подавление повторов (cooldown) выполняются строго на октябре.
- **Подробнее:** [README_TASK_5.md](README_TASK_5.md), [reports/downtime/risk_map.html](reports/downtime/risk_map.html), `Downtime.ipynb`.

---

## 5. Сводная таблица реальных результатов (ноябрьский holdout, полный датасет)

| Часть | Задача / сценарий | Baseline (метод → метрика) | Лучшая модель → метрика | Изменение vs baseline | Источник |
|---|---|---|---|---|---|
| **1** | Длительность сессии (`test`, `n=1 105 935`) | `user_hour 28d`: MAE `1 917,91 с` (`Global median`: `2 185,24 с`) | **`Two-stage Long/Short`**: MAE **`1 609,32 с`**, MedAE `614,00 с`, RMSE `2 835,02 с` | **−16,09%** MAE (−26,35% vs Global) | [results_duration/metrics.csv](results_duration/metrics.csv) |
| **1** | Интервалы `P10–P90` (`test`) | Номинальное покрытие `80,0%` | `CatBoost MultiQuantile + CQR`: покрытие **`78,98%`**, ширина `5 301 с`, `pinball P50 = 822,35 с` | 0 алертов мониторинга за 30 дн. ноября | [results_duration/duration_quantile_metrics.csv](results_duration/duration_quantile_metrics.csv) |
| **2** | Предыдущий прогон · Следующая станция (`test`, `all`, `n=904 493`) | `markov`: Hit@1 `0,6023`, Hit@3 `0,7304`, Hit@5 `0,7781`, MRR@5 `0,6703` | **`CatBoostRanker`**: Hit@1 **`0,6611`**, Hit@3 **`0,8274`**, Hit@5 **`0,8640`**, MRR@5 **`0,7454`** (`cand_recall 0,9352`) | **+8,59 п.п.** Hit@5, **+9,70 п.п.** Hit@3, **+0,0751** MRR@5 | [results_next_tower/next_tower_metrics.csv](results_next_tower/next_tower_metrics.csv) |
| **2** | Предыдущий прогон · Следующая станция (`changed`, смена вышки, `n=310 962`) | `current_tower`: Hit@5 `0,0116`, MRR@5 `0,0041`; `markov`: Hit@5 `0,3713`, MRR@5 `0,1449` | **`CatBoostRanker`**: Hit@3 **`0,4985`**, Hit@5 **`0,6048`**, MRR@5 **`0,2754`** | **+23,35 п.п.** Hit@5, **+0,1305** MRR@5 vs Markov | [results_next_tower/next_tower_metrics.csv](results_next_tower/next_tower_metrics.csv) |
| **3** | Нагрузка, горизонт `15 мин` (`n=8 724 456`) | `last`: MAE `0,08824`, WAPE `29,98%` | **`CatBoost both`**: MAE **`0,08395`**, RMSE `0,27645`, WAPE **`28,52%`** | **−4,86%** MAE | [reports/load/metrics.csv](reports/load/metrics.csv) |
| **3** | Нагрузка, горизонт `60 мин` (`n=8 715 330`) | `last`: MAE `0,20021`, WAPE `67,99%` | **`CatBoost geo5`**: MAE **`0,18501`**, RMSE `0,49201`, WAPE **`62,83%`** | **−7,59%** MAE | [reports/load/metrics.csv](reports/load/metrics.csv) |
| **4a** | Кластеризация (`K=4`, `as_of=1 окт`, `9 481` польз.) | Перебор `K=2..8` (train + val) | **`KMeans (K=4)`**: val Silhouette **`0,2870`**, DB **`1,1748`**, CH **`1 727,26`** (train Sil `0,2717`, DB `1,2554`, CH `5 515,32`)¹ | Максимум val CH; seed ARI `0,9956`, walk-forward ARI `0,8842` | [reports/clustering/metrics.csv](reports/clustering/metrics.csv) |
| **4b** | Аномалии, синтетика v2 (`test`, `n=726 471`, 5 seed) | **`rule` (непрерывный ECDF-скор)**: AP **`0,3030 ± 0,0016`**, F1@1% **`0,2758`** (`P=23,5%`, `R=33,3%`) | `Isolation Forest` (`n=100, max_samples=8192`): AP `0,0957 ± 0,0010`, F1@1% `0,2081` (`P=24,1%`, `R=18,3%`)¹ | **ECDF `rule` превосходит IF** на всех бюджетах `0,5%–5%` (+0,2073 AP) | [reports/anomalies/metrics.csv](reports/anomalies/metrics.csv) |
| **4b** | Аномалии, реальные (`test`, `n=726 471`) | `rule` (q99): alert rate `3,58%` (`26 014` алертов) | `Isolation Forest` (1% бюджет): alert rate **`0,94%`** (`6 836` алертов; пересечение `5 485`)¹ | Калибровка IF удержана в бюджете ~1% | [reports/anomalies/run_manifest.json](reports/anomalies/run_manifest.json) |
| **5** | Простои `early` (`n=1 927 403`, `136 502` эп.) | `seasonal`: AP `0,3353`, event F1 `0,4491`, FP/tower-day `2,357` | **`CatBoost history`** (`thr=0,40`): AP **`0,5351`**, event F1 **`0,6336`** (`P=56,7%`, `R=71,8%`), FP/d **`0,823`** | **+0,1998** AP, **−65,1%** ложных/день | [reports/downtime/metrics.csv](reports/downtime/metrics.csv) |
| **5** | Простои `post15` (`n=217 586`, `136 651` эп.) | `seasonal`: AP `0,7037`, event F1 `0,7704`, FP/tower-day `0,844` | **`CatBoost history`** (`thr=0,40`): AP **`0,7958`**, event F1 **`0,7799`** (`P=67,0%`, `R=93,2%`), FP/d **`0,689`** | **+0,0921** AP, **−18,4%** ложных/день | [reports/downtime/metrics.csv](reports/downtime/metrics.csv) |
| **5** | Остаток простоя (`post15`, `215 672` полн. эп.) | `KM`: MAE `277,49 мин`, MedAE **`60,00 мин`** | **`CatBoost MAE`**: MAE **`267,00 мин`**, P90 AE **`578,92 мин`**, MedAE `67,56 мин` | **−3,78%** MAE (уступает по MedAE) | [reports/downtime/metrics.csv](reports/downtime/metrics.csv) |

> ¹ **Примечание по происхождению результатов:** данные части 2 относятся к версии `f589d04`. Части 3 (`load`), 4a (`clustering`), 4b (`anomalies`) и 5 (`downtime`) полностью перепрогнаны на всём датасете (`6 950 877` сессий) после интеграции и исправления ошибок аудита; часть 1 (`duration`) использует эталонные артефакты `c8c8102`, подтверждённые по SHA-256 (`19/19` файлов). Полная сводная таблица с ограничениями приведена в [reports/FINAL_METRICS.md](reports/FINAL_METRICS.md).

**Кластеры пользователей (`as_of_ts = 2014-10-01`, `9 481` пользователей, известных до 1 окт: `7 015` в 28-дневном окне + `2 466` `no_sessions_in_window`; `258` новых пользователей окт–ноя исключены):**

| Кластер | Пользователей | Доля окна (`7 015`) | Мед. сессий | Мед. длит., мин | Доля выходных (Сб–Вс) | Профиль сегмента |
|---|---:|---:|---:|---:|---:|---|
| **C0** | 1 030 | 14,7% | 127 | 66,5 | 26,3% | Длинные сессии (`long_share = 31,0%`, стационарный профиль) |
| **C1** | 2 376 | 33,9% | 296 | 11,9 | 27,4% | Высокая мобильная активность (`12,9` сессий/день, `23` вышки) |
| **C2** | 1 285 | 18,3% | 21 | 4,4 | 13,3% | Низкая будничная активность (фоновый сегмент) |
| **C3** | 352 | 5,0% | 11 | 4,6 | 75,0% | Активность преимущественно в выходные (Сб–Вс) |
| **-1 (`insufficient_history`)** | 1 972 | 28,1% | 2 | 3,6 | 0,0% | Недостаточно истории (`< 4` сессий за 28 дней) |
| **-1 (`no_sessions_in_window`)** | 2 466 | — (вне окна) | 0 | — | — | Известны до 1 окт, но не имели сессий в 28-дневном окне |

---

## 6. Установка окружения

Рекомендуется **Python 3.11–3.13** (проверено на Python 3.13.5 Windows и Python 3.12 Linux).

```bash
pip install -r requirements.txt
```

> Дополнительно сохранены `requirements-lock.txt` (67 проверенных прямых и транзитивных зависимостей для Python 3.13.5 на Windows) и `requirements-load.txt` (оригинальный pinned-снимок для частей 3 и 5 на Linux CPU).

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

[GitHub Actions](.github/workflows/tests.yml) запускает тесты на Ubuntu 24.04 с Python 3.12 при каждом push в ветку с этим workflow и для pull request в `main` и `integration/final`. Для локальной проверки после установки зависимостей выполните

```bash
python -m pip check
python -m pytest -q -rs tests/
```

На свежем клоне три проверки пропускаются, поскольку им нужны подготовленные данные и результаты обучения. Причины пропусков видны в отчёте pytest. Контрольные суммы опубликованных файлов части 1 проверяются всегда. Для полной проверки сначала выполните подготовку данных и обучение части 1 из раздела 7.

---

## 8. Ограничения решения и условия использования данных

- **Наблюдаемые сессии ≠ телеметрия сети:** журнал фиксирует только интернет-сессии пользователей; длительная неактивность базовой станции (`downtime`) не доказывает техническую аварию оборудования, а может отражать низкий спрос (особенно ночью и на редких станциях).
- **Ретроспективная модель доставки:** предполагается немедленная доступность событий `START`/`END`; реальная задержка доставки логов в биллинге не моделируется.
- **Ограничения отдельных моделей:** в предыдущем прогоне части 2 при смене вышки (`changed`) `CatBoostRanker` смещён в пользу текущей станции (`Hit@1 = 0,0454` при `Hit@5 = 0,6048`); в части 3 при экстремальных всплесках нагрузки выше `P95` простое последнее значение точнее CatBoost MAE (`+10,2% / +28,0%` MAE); в части 4b отсутствуют истинные метки инцидентов, а на нециркулярном синтетическом бенчмарке v2 непрерывный ECDF-скор (`rule`) объективно превосходит Isolation Forest (`AP 0,3030` vs `0,0957`); в части 5 при пороге `0,40` без лимита возникает нагрузка `74 799` FP за ноябрь (`early`, медиана опережения `0 мин`, доля заблаговременных `39,9%`; при причинном бюджете `50/сутки` Precision достигает `90,5%`, но Recall снижается до `0,98%`), а регрессия остатка имеет смещение `−167 мин` из-за тяжёлого хвоста `>24 ч`.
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
│   └── load_smoke.yaml             # Облегчённый конфиг smoke-теста (наследует default.yaml через extends)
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
│   ├── test_anomalies.py           # Автотесты части 4b (12 тестов)
│   ├── test_downtime.py            # Автотесты части 5 (14 тестов)
│   └── test_integration.py         # Интеграционные и регрессионные тесты (15 тестов)
├── results_duration/               # Отчётные CSV/JSON-метрики и SHA-256 манифест части 1
├── results_next_tower/             # Метрики, feature_importance, model_metadata и манифест части 2
├── reports/
│   ├── FINAL_STRICT_AUDIT.md       # Финальный отчёт по устранению замечаний AUD-01–AUD-17
│   ├── PRESENTATION_UPDATES.md     # Рекомендации по обновлению презентации Jazz_Team_Telecom.pptx
│   ├── FINAL_METRICS.md            # Единая сводная таблица всех 5 частей для финальной защиты
│   ├── INTEGRATION_AUDIT.md        # Интеграционный аудит сборки проекта
│   ├── AUDIT_PART1.md              # Технический аудит части 1
│   ├── load/                       # Результаты, метрики, анализ 5 режимов и графики части 3
│   ├── clustering/                 # Метрики, профили кластеров и манифест полного прогона части 4a
│   ├── anomalies/                  # Метрики (v2) и манифест полного прогона части 4b
│   └── downtime/                   # Метрики, анализ бюджетов/ошибок, манифест, график и карта рисков
├── *.ipynb                         # 8 выполненных ноутбуков (включая Next_Tower.ipynb)
├── README_TASK_3.md                # Детальная методика части 3
├── README_TASK_5.md                # Детальная методика части 5
├── requirements.txt                # Единый список зависимостей проекта
├── requirements-lock.txt           # Проверенный снимок прямых и транзитивных зависимостей (Python 3.13)
├── requirements-load.txt           # Оригинальный pinned-снимок частей 3 и 5 (Linux)
├── .gitattributes                  # Сохранение переводов строк для SHA-256 артефактов
└── .gitignore                      # Исключения больших данных, моделей и временных каталогов
```
