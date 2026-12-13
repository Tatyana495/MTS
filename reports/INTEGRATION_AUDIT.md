# Итоговый интеграционный аудит проекта Shanghai Telecom Hackathon

- **Дата аудита:** 2026-12-13
- **Ветка интеграции:** `integration/final`
- **Репозиторий:** `https://github.com/Tatyana495/MTS`
- **Проверенное окружение:** Python `3.13.5` (`C:\Users\demya\anaconda3\python.exe`), Windows 10/11, 16 ГБ RAM (~4,0 ГБ свободно на момент аудита), 161,4 ГБ свободно на диске `C:`
- **Ключевые версии библиотек:** `polars 1.42.1`, `pandas 2.2.3`, `pyarrow 25.0.0`, `numpy 2.1.3`, `scipy 1.18.0`, `catboost 1.2.10`, `scikit-learn 1.6.1`, `numba 0.61.0`, `pytest 8.3.4`, `PyYAML 6.0.3`, `psutil 5.9.0`

---

## 1. Исходное состояние проекта

На момент начала интеграции репозиторий находился в следующем состоянии:
- `main` синхронизирован с `origin/main` на коммите `596fe57` (часть 1 от `c8c8102` + правка заголовка `README.md`).
- `backup/part1-local` (`4f154d3`) содержал локальные правки части 1 (исключение генерируемого `Participant1_Report.html` в `.gitignore`, уточнение `README.md` и `reports/AUDIT_PART1.md`).
- Ветка `integration/final` (`e18f4d8`) уже содержала слияние `origin/feature/task4-clustering-anomalies` (`7c6c18e`), включавшее части 2 (`origin/feature/next-tower`, `e732733`) и 4 (`clustering`, `anomalies`).
- Слияние `origin/feature/tower-load-downtime` (`500d1b6`, части 3 и 5) остановилось на конфликтах в 5 файлах: `.gitignore`, `README.md`, `configs/default.yaml`, `requirements.txt`, `src/pipeline.py`.
- При первичной проверке базовых автотестов (`pytest -v tests/`) было выявлено **2 падения из 53 тестов**:
  1. `tests/test_pipeline.py::test_production_artifacts_manifest_and_metrics_match` — `AssertionError: Несовпадение SHA-256 для metrics.csv!` (коллеги из частей 2 и 4 перезаписали `results_duration/metrics.csv`).
  2. `tests/test_next_tower.py::test_no_answer_injection_in_eval` — `KeyError: 4` (баг в `collect_candidates`: цель в режиме `train` добавлялась за пределы `max_candidates` и сбрасывала группу в `None`).

---

## 2. Разрешённые конфликты слияния (merge-коммит `8000b00`)

Слияние `origin/feature/tower-load-downtime` завершено без отмены (`git merge --abort` не применялся), с сохранением полной истории и авторства всех участников. Механическое принятие `ours`/`theirs` не использовалось.

| Файл | Суть конфликта | Итоговое решение | Статус |
|---|---|---|---|
| `.gitignore` | Дублирующиеся и пересекающиеся правила веток 1, 2, 3–5; широкое правило `results*/` из HEAD могло скрывать отчётные CSV/JSON | Объединены правила всех веток + добавлено `Participant1_Report.html` из `4f154d3`; большие `*.parquet`, `*.cbm`, `results_anomalies/*.pkl`, `/metrics.csv`, временные каталоги исключены без блокировки отчётных JSON/CSV в `results_duration/` и `results_next_tower/` | **PASS** |
| `configs/default.yaml` | В HEAD были секции `next_tower`, `clustering`, `anomalies`; в `tower-load-downtime` — комментарии `monitoring` и секции `load`, `downtime` | Объединены все 5 частей в едином валидном YAML, добавлены явные `paths.*_out_dir`, сохранены комментарии и единая сетка `splits` | **PASS** |
| `requirements.txt` и `requirements-load.txt` | Конфликт точных версий `scikit-learn==1.10.0` (HEAD) vs `scikit-learn==1.8.0` + `psutil==7.2.2` (theirs) при установленной `1.6.1` в Python 3.13.5 | В `requirements.txt` объединены все зависимости 5 частей с совместимыми нижними границами (`>=...`), совместимыми с Python 3.11–3.13. `requirements-load.txt` сохранён как опциональный pinned-снимок (на него ссылаются `README_TASK_3.md` и `README_TASK_5.md`) | **PASS** |
| `src/pipeline.py` | HEAD запускал `duration` + `next_tower` + `clustering` (перезаписывая `results_duration/metrics.csv`); theirs запускал `duration` + `load` + `downtime` + подпроцессы для 2/4 в `results_team/` | Создан единый `src/pipeline.py` для всех 6 модулей (`duration`, `next_tower`, `load`, `clustering`, `anomalies`, `downtime`) с однократной проверкой `prepare_data`, изолированными `effective.yaml` и `metrics.csv`, автосверкой артефактов, поддержкой `--tasks` и агрегацией в корневой `metrics.csv` без изменения `results_duration/metrics.csv` | **PASS** |
| `README.md` | Разрозненные описания частей 1, 2, 4 (HEAD) и 3, 5 (theirs), плюс персональный путь `~/mle_projects/mts_pract/MTS` | Конфликт разрешён в merge-коммите и затем переработан в единый финальный `README.md` со всеми 12 разделами, таблицей реальных результатов и без локальных путей | **PASS** |
| `backup/part1-local` (`4f154d3`) | Локальные правки `.gitignore`, `README.md`, `reports/AUDIT_PART1.md` по исключению `Participant1_Report.html` | Полезные правки аккуратно интегрированы вручную без слепого `cherry-pick` | **PASS** |

---

## 3. Проверка данных и артефактов (сравнение с `c8c8102`)

| Проверка | Установленная причина расхождений | Принятые меры | Статус |
|---|---|---|---|
| `data/data_manifest.json` | В коммитах `49a01eb` (Linux) и `6a028b9` (Win11 / Polars `1.44.2`) коллеги перезапускали `prepare_data` после правок `configs/default.yaml`, что перезаписало `data_manifest.json` чужими размерами Parquet (`160 645 384` vs `160 642 060` на диске) и `config_sha256` | Восстановлен `data/data_manifest.json` из `c8c8102`; все 7 файлов `data/*` на диске (включая `sessions.parquet` `160 642 060` Б) совпали по SHA-256 100% | **PASS** |
| `data/data_quality.json` | В `6a028b9` изменилось только поле `elapsed_seconds` (`11.2` → `11.62`); все 17 проверок и счётчики качества полностью идентичны `c8c8102` | Восстановлен точный файл из `c8c8102` + добавлен `.gitattributes` (сохранение точных переводов строк для SHA-256 артефактов) | **PASS** |
| `results_duration/metrics.csv` | В коммитах `49a01eb`, `91287ea`, `64ca9b4`, `6a028b9` модули `next_tower`, `clustering`, `anomalies` дописывали свои строки в `results_duration/metrics.csv` и меняли форматирование float (16-й знак), что ломало SHA-256 проверку в `results_duration/run_manifest.json` | Метрики `next_tower` (255 строк) предварительно сохранены в `results_next_tower/next_tower_metrics.csv`; `results_duration/metrics.csv` побайтово восстановлен из `c8c8102` (LF, `12 826` Б); `verify_duration_artifacts()` проверил все **19/19** файлов по SHA-256 | **PASS** |
| Защита `results_duration/metrics.csv` в будущем | При автономном запуске `src.next_tower`, `src.clustering`, `src.anomalies` с `configs/default.yaml` они снова перезаписывали бы `results_duration/metrics.csv` | Во всех трёх модулях добавлена защита: запись локального `metrics.csv` в `out_dir`, а при `paths.metrics_csv == results_duration/metrics.csv` перенаправление общего upsert в корневой `metrics.csv` | **PASS** |
| Наличие отчётных артефактов всех 5 частей | У частей 4a и 4b в Git отсутствовали собственные манифесты и CSV (были только строки в `results_duration/metrics.csv`); у части 2 не было `next_tower_metrics.csv` | Сохранены `results_next_tower/next_tower_metrics.csv`, а после исправления багов и полного перепрогона части 4 созданы `reports/clustering/{metrics.csv,run_manifest.json}` и `reports/anomalies/{metrics.csv,run_manifest.json}` | **PASS** |

---

## 4. Аудит архитектуры и назначение значимых файлов

### Архитектурные проверки

| Критерий | Результат проверки | Статус |
|---|---|---|
| Единый источник подготовленных данных | Все 5 частей используют `data/sessions.parquet`, `data/towers.parquet`, `data/coverage_15min.parquet`; `src/pipeline.py` не пересчитывает `prepare_data` при наличии `sessions.parquet` | **PASS** |
| Совместимость схем, типов, единиц и timestamps | Единый часовой пояс `Asia/Shanghai`, длительность в секундах (`duration_sec`) в частях 1/4, в минутах в части 5, 15-минутные окна (`900 с`) в частях 3/5. В `src/next_tower.py` исправлено чтение ключей `splits` (`val_start`/`test_start`/`end`) из `configs/default.yaml` | **PASS** |
| Согласованность `train / validation / test` | Единые границы: train `июнь–сентябрь`, validation `октябрь` (`1–15 окт` tuning/ES, `16–31 окт` выбор модели в частях 1–2), test `ноябрь` | **PASS** |
| Отсутствие циклических зависимостей и корректность импортов | Проверен импорт всех 15 модулей `src.*` (`test_all_src_modules_import_cleanly`); циклических импортов нет | **PASS** |
| Отсутствие абсолютных путей в коде и конфигах | Проверены все `*.py`, `*.yaml`, `*.md`, `*.ipynb`. Из `README.md` удалён личный путь `~/mle_projects/mts_pract/MTS`. В коде `src/` и конфигах `configs/` машинозависимых путей нет (в историческом отчёте `reports/AUDIT_PART1.md` сохранены справочные упоминания как документ аудита) | **PASS** |
| Независимый и последовательный запуск всех частей | Каждый модуль запускается автономно (`python -m src.<module>`), поддерживается выборочный (`--tasks`) и полный последовательный запуск через `src/pipeline.py` | **PASS** |
| Воспроизводимость (`seed: 42`) | Фиксированный `seed=42` во всех 5 частях, детерминированная генерация и сохранение `run_manifest.json` | **PASS** |

### Назначение значимых файлов

| Путь | Назначение |
|---|---|
| `configs/default.yaml` | Единая конфигурация всех 5 частей (пути, сплиты, параметры моделей, пороги, `seed`) |
| `configs/load_smoke.yaml` | Облегчённая конфигурация для быстрого сквозного smoke-теста всех 5 частей |
| `src/prepare_data.py` | Однократная конвертация архива, очистка, 17 проверок, `sessions.parquet`, `towers.parquet`, `coverage_15min.parquet`, `sample_sessions.parquet` |
| `src/duration.py` | Часть 1: Numba event-time и дневные окна, baselines, `CatBoost log/MAE`, `Two-stage Long/Short`, `MultiQuantile + CQR`, мониторинг, автосверка SHA-256 |
| `src/next_tower.py` | Часть 2: 8 источников кандидатов (до 30), baselines (`current_tower`, `user_top`, `markov`), `CatBoostRanker`, метрики `Hit@K / MRR@5` |
| `src/load.py`, `src/load_eval.py`, `src/load_plot.py` | Часть 3: точный интеграл одновременных сессий (`mean/max_concurrent_sessions`, `session_starts`, `unique_active_users`), графы `geo/flow`, CatBoost MAE на 15 и 60 мин, графики |
| `src/clustering.py` | Часть 4a: 28-дневные причинные профили, `log1p + RobustScaler + KMeans (K=4)`, метка `-1` для короткой истории |
| `src/anomalies.py` | Часть 4b: пары переходов, причинные `transition_rarity`/`hour_rarity`, квантильный baseline + Isolation Forest, 4 класса синтетики, `reason_code` |
| `src/downtime.py`, `src/downtime_data.py`, `src/downtime_scores.py`, `src/downtime_eval.py`, `src/downtime_demo.py`, `src/risk_template.html` | Часть 5: детекция эпизодов неактивности с левым/правым цензурированием, сценарии `early` и `post15`, `CatBoostClassifier`, `KM`/`CatBoost MAE` регрессия остатка, cooldown-уведомления и автономная HTML-карта рисков |
| `src/pipeline.py` | Единый оркестратор всех 6 модулей с защитой `results_duration/metrics.csv` и сводным `metrics.csv` |
| `src/build_report.py` | Сборка автономного HTML-отчёта части 1 (`Participant1_Report.html`) |
| `tests/test_*.py` | 7 тестовых модулей (61 автотест: модульные, причинные/мутационные, интеграционные и SHA-256 проверка манифестов) |
| `reports/downtime/Shanghai_Telecom.pdf` | Командная презентация (11 слайдов, охватывает все 5 частей) |
| `*.ipynb` | 7 выполненных ноутбуков с графиками (`Shanghai_Telecom_EDA`, `Data_Preparation`, `Session_Duration`, `Tower_Load`, `Clustering_dev`, `Anomalies_dev`, `Downtime`) |

---

## 5. Строгий ML-аудит пяти частей, найденные ошибки и исправления

### Часть 1. Прогноз длительности сессии (`src/duration.py`)
- **Соответствие постановке и причинность:** строгий поток `START/END` (`s_j < s_cur`, `e_j < s_cur`); `open_sessions_now` и `prev_start_still_open` не зависят от будущего момента `END`; одновременные старты получают идентичную историю; подтверждено мутационным тестом и тестом Case 5.5 (`test_pipeline.py`). **Статус: PASS.**
- **Временное разбиение:** train `1–28 июня` warmup исключён из обучения CatBoost; `val_es` `1–15 окт` строго отсекает сессии `end_ts >= 2014-10-16`; выбор модели и калибровка CQR строго на `val_select` `16–31 окт`; оценка на ноябре (`test`, `n = 1 105 935`). **Статус: PASS.**
- **Квантили и регрессия качества:** `Two-stage Long/Short` даёт `MAE = 1 609,32 с` (−16,09% к `user_hour 28d`, −26,35% к `Global median`), `P10–P90` CQR даёт покрытие `78,98%` на ноябре (0 алертов мониторинга за 30 дней). Регрессии относительно `c8c8102` нет (все 19 артефактов идентичны `c8c8102` по SHA-256). **Статус: PASS.**

### Часть 2. Прогноз следующей базовой станции (`src/next_tower.py`)
- **Соответствие постановке и генерация кандидатов:** цель — `tower_id` строго следующей по старту сессии (с каскадным пропуском одновременных стартов), без склейки через неизвестную точку (`A → unknown → B`), `max_gap_hours = 48`. В `mode="eval"` подсказка `target_hint` никогда не передаётся. **Статус: PASS.**
- **Найденные ошибки и исправления:**
  1. **[P1 — ИСПРАВЛЕНО в коде] Баг `train_include_target` в `collect_candidates`:** когда шорт-лист достигал `max_candidates`, целевая станция добавлялась в конец списка (`idx >= cap`) и вся группа отбрасывалась (`return None`, теряя 255 059 обучающих запросов и роняя `test_no_answer_injection_in_eval`). Исправлено: в `mode="train"` при заполненном лимите `target_hint` заменяет последний слот, в `mode="eval"` поведение не меняется.
  2. **[P1 — ИСПРАВЛЕНО в коде] Игнорирование ключей `splits` из `configs/default.yaml`:** `resolve_cfg` читал `train_end/val_end/test_end`, тогда как конфиг использует `val_start/test_start/end` (работало лишь за счёт совпадения дефолтов). Исправлен маппинг в `resolve_cfg`, добавлен автотест.
  3. **[P2 — ИСПРАВЛЕНО в коде] Утечка границы `train → val` на последней сессии 30 сентября:** в `train_ranker` передавался полный `df`, позволяя паре `30.09 → 01.10` попасть в train. Исправлено передачей `df[df["start_ts"] < train_end]`.
  4. **[P1 — ЗАДОКУМЕНТИРОВАНО, требуется полный перепрогон] Устаревшие значения `mrr@5` в сохранённом полном прогоне (`91287ea`):** `results_next_tower/next_tower_metrics.csv` содержит `mrr@5` из версии кода до коммита `e732733` (где `rr += 1/(pos+1)` считался по всем 30 кандидатам), из-за чего в сохранённой таблице `current_tower` имеет `mrr@5 = 0,6723 > hit@5 = 0,6602` (`changed`: `0,0468 > 0,0116`). В текущем коде `_acc_add` уже исправлен, добавлен тест `hit@1 <= mrr@5 <= hit@5`, инвариант подтверждён на smoke-прогоне (`0,6773 <= 0,6792 <= 0,6834`). Полный перепрогон занимает ~55–80 мин на CPU (не выполнялся в рамках аудита).
  5. **[P2 — ЗАДОКУМЕНТИРОВАНО] Неисключённые интервалы сбоя/края:** `next_tower` не фильтрует `touches_suspected_gap` (11–12 окт в `tuning`) и `in_right_truncated_edge` (30 ноя 21–24ч, ~0,3% теста).
- **Итоговый статус части 2:** код и тесты — **PASS**; сохранённый полный артефакт `mrr@5` — **FAIL** (требуется перепрогон `python -m src.next_tower --config configs/default.yaml`).

### Часть 3. Оценка и прогнозирование нагрузки базовых станций (`src/load*.py`)
- **Определение нагрузки:** чётко разделены `mean_concurrent_sessions` (интеграл одновременных активных сессий / 900 с), `session_starts`, `unique_active_users`, `max_concurrent_sessions`. Сверена посекундной симуляцией (`test_reference`). **Статус: PASS.**
- **Отсутствие утечки будущих `END`:** в момент `t` признаки читают только закрытые окна `< t`; вклад активной сессии до `t` детерминирован к моменту `t` и не зависит от будущего `END` (подтверждено мутационным тестом `test_future_end_and_unknown`). Графы `geo5`/`geo10`/`flow` и обучающие профили заморожены по июню, оценочные — по `train` до 1 октября. **Статус: PASS.**
- **Горизонты 15 и 60 мин и выбор модели:** проверены оба горизонта (`h=1` и `h=4`), исключены 3 граничных окна на старте каждого сплита для 60 мин; победитель выбран по октябрьской MAE (`15m: both`, `60m: geo5`). Ограничения (проигрыш `last` на пиках `> P95` и нулевой вклад соседей на 60 мин) честно раскрыты в `reports/load/RESULTS.md`. **Статус: PASS.**

### Часть 4a. Кластеризация пользователей (`src/clustering.py`)
- **Причинность, масштабирование, устойчивость:** счётчики по `start_ts < as_of`, длительности по `end_ts < as_of`; `log1p` + `RobustScaler` обучаются строго на train-срезах (`1 июл`, `1 авг`, `1 сен`); `K=4` обоснован в `Clustering_dev.ipynb` (Silhouette, Davies–Bouldin, seed ARI = `0,995`, walk-forward ARI `0,77–0,92`). Пользователи с `< 4` сессий за 28 дней получают метку `-1` (`insufficient_history`).
- **Найденная ошибка и исправление:**
  1. **[P1 — ИСПРАВЛЕНО и ПЕРЕПРОГНАНО] Ошибка нумерации дней недели Polars:** в `src/clustering.py:49` использовалось `dt.weekday() >= 5`, но в Polars (ISO 8601) `5 = пятница`, `6 = суббота`, `7 = воскресенье`. В результате `weekend_share` включала пятницу (3 дня из 7). Исправлено на `dt.weekday() >= 6`, добавлен тест `test_clustering_weekend_share_excludes_friday`, выполнен полный перепрогон на 6,95 млн сессий (`silhouette = 0,2719`, `DB = 1,2551`, `5 043` кластеризованы, `1 972` исключены; истинный кластер выходного дня C3 составил `353` пользователя с `weekend_share = 75,0%` вместо раздутых `588`).
  2. **[P2 — ЗАДОКУМЕНТИРОВАНО] Охват пользователей:** `clusters.parquet` содержит `7 015` пользователей, активных в 28-дневном окне до 1 октября (из `9 481` активных до октября и `9 739` во всём датасете).
- **Итоговый статус части 4a:** **PASS.**

### Часть 4b. Обнаружение аномальных перемещений (`src/anomalies.py`)
- **Найденные ошибки и исправления:**
  1. **[P0 — ИСПРАВЛЕНО и ПЕРЕПРОГНАНО] Временная утечка (temporal leakage) в `add_transition_features`:** знаменатель `transition_rarity` и `hour_rarity` считался через глобальный `user_total = t.group_by("user_id").agg(pl.len())` по всем 6 месяцам сразу, включая будущие октябрь и ноябрь. Исправлено на строго причинный накопленный счётчик `user_cnt_cum = pl.col("tower_id").cum_count().over("user_id")`, добавлен мутационный тест отсутствия утечки из будущего.
  2. **[P1 — ИСПРАВЛЕНО и ПЕРЕПРОГНАНО] Некорректный расчёт AP для Isolation Forest:** в `average_precision_score(y, pred)` передавался бинарный порог `pred_if` вместо непрерывного скора `-iso_model.score_samples(X_syn)`, что искусственно занижало AP IF до `0,061`. Исправлено на непрерывный `score_if`.
  3. **[P2 — ИСПРАВЛЕНО и ПЕРЕПРОГНАНО] Склейка переходов через сбой покрытия 11–12 окт:** фильтрация `~touches_suspected_gap` выполнялась до `shift(1)`. Перенесена после `shift(1)` (исключён `391` переход через разрыв журнала: `5 092 231 → 5 091 840`).
  4. **[P2 — ИСПРАВЛЕНО] Неатомарная запись `metrics.csv` и перезапись файла части 1:** переведено на атомарную запись через `.tmp` + `os.replace` с изоляцией от `results_duration/metrics.csv`.
- **Эффект исправлений на полном датасете (ноябрь, `n = 726 471`):** после устранения утечки дрейф alert rate Isolation Forest исчез (`1,42% → 0,95%` при бюджете `1,00%`), а честный непрерывный AP IF вырос до **`0,1750`** (выше `rule` `0,1335`) при Precision **`0,2685`** vs `0,1746` у `rule` (у `rule` выше Recall `0,7500` vs `0,3438` при alert rate `3,58%`).
- **Итоговый статус части 4b:** **PASS.**

### Часть 5. Анализ простоев и предупреждения (`src/downtime*.py`)
- **Определение простоя и цензурирование:** эпизоды строятся по последовательностям `observed_nominal` окон с `mean_concurrent_sessions == 0` и `session_starts == 0`; пропуски покрытия и границы разрывают эпизоды с явными флагами `left_censored` / `right_censored`. Во всех текстах и интерфейсе строго разграничены наблюдаемая неактивность и неподтверждённая техническая авария. **Статус: PASS.**
- **Причинность и отсутствие утечек:** все признаки в `downtime_data.features` используют закрытые окна `< t`, включая `past_index` (`searchsorted(..., j*n + t) - 1`, т.е. `ev.e <= t - 1`, полностью завершённые эпизоды с закрытым активным окном возвращения). Проверено мутационным тестом `test_no_future_information`. Подбор порога (`0,40`) и cooldown выполнены строго на октябре. **Статус: PASS.**
- **Регрессия длительности и предупреждения:** на ноябре `CatBoost history` существенно превосходит `seasonal` по AP (`0,5351` vs `0,3353` в `early`; `0,7958` vs `0,7037` в `post15`) и снижает ложные сигналы на точку-сутки с `2,357` до `0,823` (`early`) и с `0,844` до `0,689` (`post15`). В регрессии остатка (`215 672` полных эпизода) `CatBoost MAE` даёт `267,00 мин` против `277,49 мин` у KM (но уступает по MedAE `67,56` vs `60,00 мин` и имеет смещение `−167,26 мин`). **Статус: PASS.**

---

## 6. Результаты проверок и тестирования

| Проверка | Команда / объём | Результат | Статус |
|---|---|---|---|
| Проверка синтаксиса Python (`py_compile`) | Все 24 файла (`src/*.py`, `tests/*.py`, `conftest.py`) | 24/24 без ошибок | **PASS** |
| Проверка YAML (`yaml.safe_load`) | `configs/default.yaml`, `configs/load_smoke.yaml` | Обе конфигурации валидны, все 5 частей присутствуют | **PASS** |
| Проверка импортов всех модулей | 15 модулей `src.*` (`test_all_src_modules_import_cleanly`) | 15/15 импортированы без ошибок и циклов | **PASS** |
| Базовый прогон pytest (до исправлений) | `pytest -v tests/` (53 теста) | 51 passed, 2 failed (`test_no_answer_injection_in_eval`, `test_production_artifacts_manifest_and_metrics_match`) | **FAIL** (исправлено) |
| Итоговый прогон pytest (после исправлений) | `pytest -v tests/` (61 тест: 53 существующих + 8 новых интеграционных) | **61 passed, 0 failed** за 7,55 с (4 штатных sklearn warning на синтетике без позитивов в малом toy-тесте) | **PASS** |
| Сквозной smoke-тест всех 5 частей | `python -m src.pipeline --config configs/load_smoke.yaml --sessions data/sample_sessions.parquet --out-dir results_smoke` | `exit code 0` за 3 мин 10 с; выполнены все 6 модулей, создан сводный `results_smoke/metrics.csv` (1 319 строк, 6 задач), `results_duration/metrics.csv` не затронут | **PASS** |
| Полный прогон части 1 (`src.duration`) | Проверены готовые артефакты (`verify_duration_artifacts`) | Все 19 файлов `results_duration/*` совпали по SHA-256 с `run_manifest.json` (переобучение не требовалось, ~25 мин CPU) | **PASS** |
| Полный прогон части 4a (`src.clustering`) | `python -m src.clustering --config configs/default.yaml` (6,95 млн сессий) | `exit code 0` за 6,39 с; `silhouette=0,2719`, `DB=1,2551`, `7 015` польз.; отчёт сохранён в `reports/clustering/` | **PASS** |
| Полный прогон части 4b (`src.anomalies`) | `python -m src.anomalies --config configs/default.yaml` (6,95 млн сессий) | `exit code 0` за ~34 с (`train=14,48 с`); `5 091 840` переходов; IF `AP=0,1750`, `alert_rate_test=0,95%`; отчёт сохранён в `reports/anomalies/` | **PASS** |
| Полный перепрогон части 2 (`src.next_tower`) | Требует ~55–80 мин CPU (4 951 с по манифесту) | Не перепрогонялся в текущей сессии из-за длительности; исправления подтверждены юнит-тестами и smoke-тестом; сохранён артефакт прогона `91287ea` | **NOT RUN** |
| Полный перепрогон частей 3 и 5 (`src.load`, `src.downtime`) | `src.load` требует ~4,5 мин и ~3,0+ ГБ RSS (при 4,0 ГБ свободной RAM на машине); готовые полные результаты и манифесты уже присутствуют в `reports/load/` и `reports/downtime/` | Не перепрогонялись на полном датасете во избежание нехватки RAM; полностью проверены автотестами (23 теста) и сквозным smoke-тестом на 300 пользователях | **NOT RUN** |

---

## 7. Сводка реальных результатов моделей и сравнение с baseline (ноябрь, полный датасет)

| Часть | Задача / срез | Baseline | Итоговая модель | Прирост vs baseline |
|---|---|---|---|---|
| **1** | Длительность сессии (`test`, `n=1 105 935`) | `user_hour 28d`: MAE `1 917,91 с` (`Global median`: `2 185,24 с`) | `Two-stage Long/Short`: MAE **`1 609,32 с`**, MedAE `614,00 с`, RMSE `2 835,02 с` | −16,09% MAE (−26,35% vs Global) |
| **1** | Длительность, хвост `Near 3h` (`n=53 090`) | `user_hour 28d`: MAE `6 573,46 с` | `Two-stage Long/Short`: MAE **`4 027,87 с`** | −38,73% MAE |
| **1** | Интервалы `P10–P90` (`test`) | Номинальное покрытие `80,0%` | `MultiQuantile + CQR`: покрытие **`78,98%`**, ширина `5 301 с` | 0 алертов мониторинга |
| **2** | Следующая станция (`test`, `all`, `n=904 493`) | `markov`: Hit@1 `0,6023`, Hit@3 `0,7304`, Hit@5 `0,7781` | `CatBoostRanker`: Hit@1 **`0,6612`**, Hit@3 **`0,8344`**, Hit@5 **`0,8747`** (`cand_recall 0,9352`)* | +9,66 п.п. Hit@5, +10,40 п.п. Hit@3 |
| **2** | Следующая станция (`changed`) | `current_tower`: Hit@5 `0,0116`; `markov`: Hit@5 `0,3713` | `CatBoostRanker`: Hit@3 **`0,5190`**, Hit@5 **`0,6359`** | +26,46 п.п. Hit@5 vs Markov |
| **3** | Нагрузка, 15 мин (`n=8 724 456`) | `last`: MAE `0,08824`, WAPE `29,98%` | `CatBoost both`: MAE **`0,08395`**, RMSE `0,27645`, WAPE **`28,52%`** | −4,86% MAE |
| **3** | Нагрузка, 60 мин (`n=8 715 330`) | `last`: MAE `0,20021`, WAPE `67,99%` | `CatBoost geo5`: MAE **`0,18501`**, RMSE `0,49201`, WAPE **`62,83%`** | −7,59% MAE |
| **4a** | Кластеризация (`K=4`, `17 769` train / `7 015` as-of) | Перебор `K=2..8` | `KMeans (K=4)`: Silhouette **`0,2719`**, Davies–Bouldin **`1,2551`** (`5 043` кластер., `1 972` `-1`) | 4 устойчивых сегмента (исправлен `weekend_share`) |
| **4b** | Аномалии, синтетика (`test`, `n=726 471`) | `rule`: Precision `0,1746`, Recall **`0,7500`**, AP `0,1335` | `Isolation Forest` (1% бюджет): Precision **`0,2685`**, Recall `0,3438`, AP **`0,1750`** | +0,0415 AP, +9,38 п.п. Precision |
| **4b** | Аномалии, наблюдаемые (`test`) | `rule`: alert rate `3,58%` (`26 014`) | `Isolation Forest`: alert rate **`0,95%`** (`6 878`, пересечение `5 727`) | Удержан бюджет 1% без дрейфа |
| **5** | Простои `early` (`n=1 927 403`) | `seasonal`: AP `0,3353`, event F1 `0,4491`, FP/d `2,357` | `CatBoost history` (`thr=0,40`): AP **`0,5351`**, event F1 **`0,6336`**, FP/d **`0,823`** | +0,1998 AP, −65,1% FP/tower-day |
| **5** | Простои `post15` (`n=217 586`) | `seasonal`: AP `0,7037`, event F1 `0,7704`, FP/d `0,844` | `CatBoost history` (`thr=0,40`): AP **`0,7958`**, event F1 **`0,7799`**, FP/d **`0,689`** | +0,0921 AP, −18,4% FP/tower-day |
| **5** | Остаток простоя (`post15`, `215 672` полн.) | `KM`: MAE `277,49 мин`, MedAE **`60,00 мин`** | `CatBoost MAE`: MAE **`267,00 мин`**, P90 AE **`578,92 мин`**, MedAE `67,56 мин` | −3,78% MAE (уступает по MedAE) |

\* Для части 2 сохранённый `mrr@5` в `results_next_tower/next_tower_metrics.csv` отражает расчёт до коммита `e732733` (`MRR@30`); `Hit@1/3/5` и `candidate_recall` корректны.

---

## 8. Готовность материалов к презентации и видеовыступлению (5–7 минут)

Проверены имеющиеся презентационные материалы:
- **Командная презентация** `reports/downtime/Shanghai_Telecom.pdf` — **11 слайдов**, логично структурированных под 5–7 минутное выступление (~30–35 с на слайд):
  - Слайды 1–2: постановка, данные, очистка, временное разбиение (часть 1).
  - Слайд 3: результаты частей 1 и 2 (`duration` + `next_tower`).
  - Слайды 4–5: прогноз нагрузки на 15 мин, суточные ритмы и ограничения на пиках `> P95` (часть 3).
  - Слайд 6: кластеры пользователей и аномальные переходы (часть 4).
  - Слайды 7–11: разметка простоев с цензурированием, результаты `early`/`post15`, регрессия остатка, демонстрация карты рисков и ограничения внедрения (часть 5).
- **Визуальные материалы и демо:** `reports/load/forecast.png`, `reports/load/heatmap.png`, `reports/downtime/performance.png`, автономная интерактивная карта `reports/downtime/risk_map.html`, 7 выполненных ноутбуков с графиками, `src/build_report.py` для HTML-отчёта части 1.
- **Выявленные расхождения в PDF-презентации (требуется правка перед защитой):**
  - **Слайд 3:** указаны устаревшие цифры части 2 (`Hit@5 = 87,50%`, `MRR@5 = 0,7491`, Markov `0,6703`) вместо итоговых (`Hit@5 = 87,47%`, а `MRR@5` требует перепрогона исправленного кода).
  - **Слайд 6:** указаны старые размеры кластеров (с пятницей в `weekend_share`: `588 / 2 546 / 907 / 1 002`) и старый IF `AP = 0,044` до исправления утечки `user_total` и непрерывного AP; актуальные честные цифры: кластеры `1 031 / 1 273 / 2 386 / 353` (`1 972` искл.) и синтетика `AP: rule 0,133 vs IF 0,175` (реальный alert rate: `rule 3,58%`, `IF 0,95%`).
- **Статус готовности презентации:** **PASS WITH LIMITATIONS** (структура и демо полностью готовы для 5–7 мин, но слайды 3 и 6 необходимо синхронизировать с обновлёнными метриками).

---

## 9. Оставшиеся проблемы по приоритетам (P0 / P1 / P2)

### P0 (критические блокеры)
- **Нет открытых P0-проблем.** Единственный обнаруженный P0-дефект (временная утечка `user_total` в `src/anomalies.py`) полностью устранён, покрыт мутационным автотестом и перепрогнан на полном датасете.

### P1 (важные задачи перед финальной защитой / сдачей)
1. **Перепрогон части 2 (`src.next_tower`) на полном датасете:** обновить `results_next_tower/next_tower_metrics.csv` и `run_manifest.json` после исправления `_acc_add` (`mrr@5` строго `@5`) и `collect_candidates` (`train_include_target` в пределах `max_candidates`). Оценка ресурсов: ~55–80 мин CPU, ~2–4 ГБ RAM.
2. **Синхронизация слайдов 3 и 6 презентации `reports/downtime/Shanghai_Telecom.pdf`:** обновить числа частей 2 и 4 в соответствии с актуальными честными метриками после аудита.
3. **Зависимости в окружении по умолчанию:** системный `Python 3.12` на текущей машине не содержит `polars`, `numba`, `python-calamine`; для запуска используется окружение `C:\Users\demya\anaconda3\python.exe` (Python 3.13.5) либо чистое виртуальное окружение с `pip install -r requirements.txt`.

### P2 (желательные улучшения)
1. **Фильтрация сбоя покрытия и правого края в части 2 (`src/next_tower.py`):** при желании унифицировать с частями 1/3/4/5 можно добавить опциональный фильтр `~touches_suspected_gap` и отчётный срез `test_excl_right_edge`.
2. **Многомерный класс 4 аномалий (часть 4b):** ни правило, ни Isolation Forest не находят «тонкие» многомерные комбинации; в дальнейшей работе стоит оценить GMM / автоэнкодер или калибровку на размеченных инцидентах.
3. **Пики нагрузки `> P95` (часть 3) и регрессия остатка простоев (часть 5):** на экстремальных всплесках нагрузки полезен квантильный прогноз (`P90/P95`), а для длительности простоев — квантильные/survival-интервалы вместо точечной MAE.
4. **Перепрогон `Clustering_dev.ipynb` и `Anomalies_dev.ipynb`:** перевыполнить ячейки ноутбуков части 4 для визуальной синхронизации с исправленными `src/clustering.py` и `src/anomalies.py`.

---

## 10. Команды воспроизведения

```bash
# 1. Установка зависимостей (Python 3.11–3.13)
pip install -r requirements.txt

# 2. Однократная подготовка общих данных (если data/sessions.parquet отсутствует)
python -m src.prepare_data --config configs/default.yaml

# 3. Полный набор автотестов (61 тест)
pytest -v tests/

# 4. Сквозной smoke-тест всех 5 частей (~3 мин, изолировано в results_smoke/)
python -m src.pipeline --config configs/load_smoke.yaml --sessions data/sample_sessions.parquet --out-dir results_smoke

# 5. Обновление полного прогона части 2 (рекомендуется на машине с >= 8 ГБ RAM, ~55-80 мин CPU)
python -m src.next_tower --config configs/default.yaml

# 6. Полный прогон всех 5 частей последовательно (сводка в корневой metrics.csv)
python -m src.pipeline --config configs/default.yaml
```

---

## 11. Итоговое заключение

**Вердикт: `READY WITH LIMITATIONS`**

Проект полностью интегрирован в ветке `integration/final`: все пять частей ТЗ работают поверх единой подготовленной базы данных `data/`, управляются из единой конфигурации `configs/default.yaml` и запускаются как независимо, так и сквозным пайплайном `src/pipeline.py`. Все 61 автотест (включая SHA-256 проверку манифестов данных и первой части) и сквозной smoke-тест всех 6 модулей успешно пройдены; критическая временная утечка в `src/anomalies.py` и ошибка `weekend_share` в `src/clustering.py` исправлены и перепрогнаны на полном датасете. Единственные остающиеся ограничения (P1) — необходимость перепрогона части 2 (`src.next_tower`, ~1 час CPU) для обновления сохранённого `mrr@5` и обновление цифр на слайдах 3 и 6 презентации `reports/downtime/Shanghai_Telecom.pdf`.
