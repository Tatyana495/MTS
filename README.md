# Shanghai Telecom Hackathon (Подготовка данных и прогноз длительности сессии)

Воспроизводимый пайплайн первой части ТЗ (`Telecom_Hackathon_Report_and_TZ.html`, редакция 2 от 4 декабря 2026 года): подготовка общих таблиц данных для всей команды и прогнозирование длительности интернет-сессии в момент её начала (`START/END` поток без утечек из будущего).

## Структура проекта

- `configs/default.yaml` — единая конфигурация дат разбиения, порогов покрытия, окон истории, гиперпараметров моделей, порогов мониторинга и `seed`.
- `requirements.txt` — зафиксированные зависимости (целевая версия по ТЗ: Python 3.11+; фактически проверено на Python 3.13.5).
- `.gitignore` — исключения Git (сырой архив, большие Parquet, бинарные `.cbm`-модели, кэши и временные каталоги).
- `src/prepare_data.py` — очистка данных, хронологическая индексация `session_id`, справочник `towers.parquet`, 15-минутное и дневное покрытие (`coverage_15min.parquet`, `coverage_calendar.parquet`), политика правого края (`duration_label_eligible` и `duration_label_eligible_excl_edge`), 17 инвариантных проверок, `data/data_manifest.json` и выборка `data/sample_sessions.parquet` (300 пользователей) для smoke-тестов команды.
- `src/duration.py` — строго причинные event-time признаки (`s_j < s_cur`, `e_j < s_cur`), мультимасштабные дневные окна (`7d/28d`), подбор shrinkage-baseline на строгом `val_es` (без сессий `15→16 окт`), `CatBoost log` / `CatBoost MAE` (2,2 млн строк, до 2 000 деревьев), двухэтапная модель `Two-stage Long/Short`, квантильный `CatBoost MultiQuantile + CQR`, мониторинг по дням/часам, атомарный upsert в общий `metrics.csv`, `run_manifest.json` и автосверка `verify_duration_artifacts`.
- `src/pipeline.py` — общая точка входа пайплайна (ТЗ, раздел 7): запускает реализованную часть 1 (`prepare_data` при отсутствии `sessions.parquet` + `duration`) и выводит статус модулей остальных участников.
- `src/build_report.py` — генератор автономного HTML-отчёта `Participant1_Report.html`.
- `tests/test_pipeline.py` — 10 автотестов (очистка, границы split, `open_sessions_now`, `prev_start_still_open`, регрессионный тест Case 5.5 на внутрибинное покрытие, нулевые сессии, точные границы окон `7d/24h`, мутационный тест отсутствия утечки будущего `END` в признаках и прогнозах CatBoost, upsert `metrics.csv`, проверка `run_manifest.json`).
- `reports/AUDIT_PART1.md` — подробный технический аудит первой части проекта.
- Ноутбуки (синхронизированы с модулями `src/`):
  - `Shanghai_Telecom_EDA.ipynb`
  - `Data_Preparation.ipynb`
  - `Session_Duration.ipynb`

## Установка и воспроизведение (фактически проверенные команды)

1. Установите зависимости (рекомендуется Python 3.11+):
```bash
pip install -r requirements.txt
```
2. Поместите исходный архив `Shanghai-Telcome-Six-Months-DataSet.zip` в корень проекта (в Git архив, промежуточные Parquet, итоговые таблицы `data/*.parquet`, модели `*.cbm` и `duration_predictions.parquet` не включаются).

3. Запустите пайплайн по ТЗ:
```bash
# 1. Подготовка общих таблиц (data/sessions.parquet, towers.parquet, coverage_15min.parquet, sample_sessions.parquet)
python -m src.prepare_data --config configs/default.yaml

# 2. Общий запуск пайплайна (часть 1: прогноз длительности + мониторинг + автосверка)
python -m src.pipeline --config configs/default.yaml

# Альтернативно: прямой запуск только модуля длительности
python -m src.duration --config configs/default.yaml

# 3. Автотесты (10/10 проверок)
pytest -v tests/test_pipeline.py

# 4. Пересборка автономного HTML-отчёта
python -m src.build_report --out Participant1_Report.html
```

Быстрый сквозной smoke-тест на малой выборке (без перезаписи основных артефактов `results_duration/`):
```bash
python -m src.pipeline --config configs/default.yaml --sessions data/sample_sessions.parquet --out-dir results_smoke
```

## Ключевые результаты (ноябрьский holdout после аудита и исправлений)

| Модель | `val_select` MAE, с (`n=576 120`) | `test` MAE, с (`n=1 105 935`) | `test` MedAE, с | `test` RMSE, с | `test_excl_right_edge` MAE, с (`n=1 102 259`) |
|---|---:|---:|---:|---:|---:|
| `Global median` | 2 090,61 | 2 185,24 | 699,00 | 3 737,21 | 2 189,25 |
| `user_hour 28d` (лучший baseline) | 1 822,51 | 1 917,91 | 836,87 | 3 135,02 | 1 920,58 |
| `CatBoost log` (1 784 дер.) | 1 625,76 | 1 720,44 | 600,18 | 2 995,74 | 1 723,41 |
| `CatBoost MAE` (2 000 дер.) | 1 532,60 | 1 629,19 | 665,49 | **2 784,29** | 1 631,69 |
| **`Two-stage Long/Short` (выбрана по 16–31 окт)** | **1 511,58** | **1 609,32** | **614,00** | 2 835,02 | **1 611,73** |

- **Разделение моделей прогноза и интервала:** точечный прогноз `predicted_duration_sec` в `duration_predictions.parquet` выдаёт победитель `Two-stage Long/Short` (`override_mae`, `tau = 0,450`), а интервал `p10_sec / p50_sec / p90_sec` — отдельная квантильная модель `CatBoost MultiQuantile + CQR` (поэтому на 1,57% строк точечный прогноз может выходить за `[P10, P90]`).
- Снижение MAE относительно лучшего baseline — **16,09%**, относительно глобальной медианы — **26,35%**.
- На хвосте `Near 3h (179–181 мин)` MAE снижена до **4 027,87 с** (**−38,73%** к baseline).
- Квантильный `CatBoost MultiQuantile + CQR` (P10–P90): на `val_select` сырое покрытие составило **80,22%** (`q80 = 0,00 с`, поэтому поправка `CQR delta = 0,00 с`); на ноябре фактическое покрытие **78,98%** при средней ширине **5 301 с**.
- Мониторинг по дням (октябрь–ноябрь): пороги по `16–31 окт` (`MAE > 1 713,2 с`, `coverage < 75%`, `|bias_shift| > 150 с` от эталона `−524,7 с`) ловят сбой `2014-10-12` и дают **0 алертов** за все 30 дней ноября.

## Ограничения и условия использования данных

Исследуются наблюдаемые интернет-сессии, а не физические KPI качества связи, объём трафика или аварии оборудования. Данные предназначены только для образовательного и некоммерческого использования; публикация исходного архива и идентификация пользователей запрещены.

Обязательные ссылки на публикации источника ([Shanghai Telecom Dataset](https://wangshangguang.github.io/telecom_dataset/)):
1. Y. Li, A. Zhou, X. Ma, S. Wang, *Profit-aware Edge Server Placement*, IEEE Internet of Things Journal, 2022.
2. Y. Guo, S. Wang, A. Zhou, J. Xu, J. Yuan, C.-H. Hsu, *User Allocation-aware Edge Cloud Placement in Mobile Edge Computing*, Software: Practice and Experience, 2020.
3. S. Wang, Y. Guo, N. Zhang, P. Yang, A. Zhou, X. Shen, *Delay-aware Microservice Coordination in Mobile Edge Computing: A Reinforcement Learning Approach*, IEEE Transactions on Mobile Computing, 2021.

## Этап 2. Прогноз следующей точки подключения (`src/next_tower.py`)

Модуль предсказывает, в какую вышку (tower) пользователь переключится в следующей сессии.
Решение строится в два этапа: генерация шорт-листа кандидатов и переранжирование градиентным бустингом
(CatBoost). Все бейзлайны и итоговая модель оцениваются на едином протоколе.

## Данные

- Источник: `data/sessions.parquet` — 6 950 877 сессий.
- Треннировочный период: 2014-06-01 … 2014-10-01, валидация выбора модели: до 2014-11-01, тест: до 2014-12-01.
- Отложенный период выбора модели (`val_select`) начинается с 2014-10-16.

## Подход

1. **Генерация кандидатов** (до 30 на запрос) из нескольких источников:
   личный топ пользователя, персональные переходы, марковская модель переходов,
   слотовые и глобальные популярности, похожие пользователи (neighbors), недавние вышки с учётом recency.
2. **Ранжировщик** — CatBoostRanker, `QueryRMSE`, 400 итераций, depth 6, lr 0.1, seed 42.
   Признаки кандидата: личная и глобальная статистика, recency, переходные вероятности, гео-признаки
   (`dist_km`, `is_neighbor`) и контекст запроса (`is_current`, `hour`, `dow`, `gap_since_prev_hours` —
   время от конца предыдущей сессии, добавлен по итогам ревью).
3. **Честное обучение списков.** В конфиге `train_include_target: drop`: если генератор не покрыл
   правильную вышку, запрос исключается из обучения (262 198 из ~337 тыс. сэмплированных).
   Ранее целевая вышка принудительно добавлялась в список (`force`), что создавало сдвиг распределения
   train/eval: в обучении правильный ответ был в 100% групп, в валидации — в 93,5%.
4. **Фильтры причинности при формировании запросов:** `min_user_history = 3`, разрыв между сессиями
   не более `max_gap_hours = 48`, обе вышки известны модели; добавлены `negative_gap`
   (исключение перекрывающихся сессий — следующая началась раньше, чем закончилась текущая)
   и `right_edge` (усечение запросов границей сплита).
5. **Выбор модели** — на отложенном периоде `val_select` сравниваются бейзлайны
   (`current_tower`, `user_top`, `markov`) и ранжировщик; лучшая модель затем оценивается на test.

Прогноз воспроизводит момент старта следующей сессии: если сессия ещё продолжается, учитывается только
прошедшее время; история обновляется по мере поступления событий.

## Метрики

- `hit@1 / hit@3 / hit@5` — доля запросов, где правильная вышка в топ-k предсказаний.
- `mrr@5` — считается строго в пределах пяти позиций: предсказания сохраняются как top-5
  (`rank ≤ 5` в `next_tower_predictions.parquet`), ранги за пределами пятёрки баллов не дают.
- `candidate_recall` — доля запросов, где правильная вышка попала в шорт-лист из 30 кандидатов
  (это потолок точности для любой модели ранжирования).
- `n_evaluable` — число запросов сегмента, дошедших до оценки.

Сегменты: `all` — все запросы; `repeated` — пользователь возвращается на ту же вышку;
`changed` — пользователь меняет вышку; `cold` — пользователи с короткой историей;
`known_only` — совпадает с `all` по составу запросов.

## Результаты (test, сегмент all, 736 683 запроса)

| Модель         | hit@1  | hit@5  | mrr@5  |
|----------------|--------|--------|--------|
| current_tower  | 0,5781 | 0,5830 | 0,5798 |
| user_top       | 0,4450 | 0,7770 | 0,5765 |
| markov         | 0,5426 | 0,7314 | 0,6144 |
| **ranker**     | **0,5951** | **0,8476** | **0,6980** |

Ключевые наблюдения:

- **Смена вышки (`changed`, 310 796 запросов):** ranker даёт hit@5 = 0,6391 против 0,0116 у
  `current_tower`; hit@1 = 0,0815 — против 0,0411 в предыдущем прогоне (удвоение: вклад режима `drop`
  и признака `gap_since_prev_hours`). Отрыв над `user_top` по hit@5 вырос с +3,6 до +3,9 п.п.,
  над `markov` — с +26,5 до +26,8 п.п.
- **Повторы (`repeated`):** `candidate_recall` = 1,0; сегмент тривиален для `current_tower`
  (правильный ответ — текущая вышка).
- **Покрытие кандидатов (потолок):** `candidate_recall` = 0,9205 (test, all) и 0,8116 на `changed`.
  Ранжировщик добирает 92% возможного на `all`, но лишь 79% на `changed` — узкое место системы сейчас
  в генераторе кандидатов для смен точки, а не в ранжировании.
- **Согласованность с валидацией:** на `val_select` (all, ranker) hit@5 = 0,8474, mrr@5 = 0,6978 —
  порядок моделей и отрывы над бейзлайнами совпадают с test.

### Устранение сдвига распределения train/eval

Сравнение с предыдущим прогоном (`run_manifest_prev.json`, `*_prev.csv`, режим `force`):

| Показатель | force (прошлый прогон) | drop (текущий) |
|---|---|---|
| Режим `train_include_target` | force | drop |
| Оценимых запросов test (all) | 904 493 | 736 683 |
| Доля повторов в test | 65,6% | 57,8% |
| Обучающих групп | ~20 000 (все с подмешанной целью) | 15 438 (только покрытые) |
| Отрыв ranker − markov, hit@5 (all) | +9,7 п.п. | +11,6 п.п. |
| Отрыв ranker − current_tower, hit@1 (all) | +0,5 п.п. | +1,7 п.п. |

Абсолютные метрики снизились, потому что изменился сам оцениваемый набор: фильтры `negative_gap` и
`right_edge` убрали преимущественно тривиальные переподключения на ту же вышку (доля повторов упала с
65,6% до 57,8%), на которых `current_tower` набирал лёгкие попадания. Сравнивать абсолюты между
прогонами некорректно — корректно сравнивать отрывы моделей внутри каждого прогона; все отрывы выросли.

### Вклад признаков (PredictionValuesChange, топ-10)

| Признак | Вклад, % |
|---|---|
| `is_current` | 28,3 |
| `user_share` | 15,3 |
| `user_trans_count` | 7,7 |
| `user_count` | 5,7 |
| `recency_hours` | 5,5 |
| `trans_count` | 5,2 |
| `trans_prob` | 5,0 |
| `recency_score` | 4,9 |
| `user_hour_count` | 4,3 |
| `gap_since_prev_hours` | 3,4 |

Доминирование `is_current` ожидаемо (две трети подключений — повторы), но при режиме `drop` модель
перестала сводиться к нему: отрыв на топ-1 вырос втрое. Новый признак контекста переезда
`gap_since_prev_hours` вошёл в топ-10 сразу после добавления. Гео-признаки (`dist_km`, `is_neighbor`)
вне топ-10 — кандидат на ревизию в следующей итерации.

## Запуск

```bash
# своп обязателен (см. «Инженерные решения»): /swapfile на 6 ГиБ, прописан в /etc/fstab
free -h | grep Swap

# запуск (лучше через nohup — переживает обрыв SSH-сессии)
cd ~/mle_projects/mts_pract/MTS
nohup python -m src.next_tower --config configs/default.yaml > logs/next_tower_drop.log 2>&1 &

# контроль прогресса и факта завершения
tail -f logs/next_tower_drop.log
ps -p \$(cat logs/next_tower.pid) -o pid,etime,%cpu,%mem,rss   # пусто = процесс завершился
tail -30 logs/next_tower_drop.log                             # без Traceback/Killed = успех

Артефакты
results_next_tower/next_tower_metrics.csv — метрики по всем сплитам, сегментам и моделям (включая candidate_recall и n_evaluable).
results_next_tower/next_tower_predictions.parquet — предсказания top-5 по каждому запросу (колонки: session_id, prediction_ts, rank, predicted_tower_id, score).
results_next_tower/ranker.cbm — обученный ранжировщик; загрузка: CatBoostRanker().load_model(...).
results_next_tower/feature_importance.csv — вклад признаков (PredictionValuesChange).
results_next_tower/run_manifest.json — полный манифест прогона: конфиг, сплит, тайминги, статистика исключений (train_stats, exclusions), выбранная модель.
*_prev.csv / run_manifest_prev.json — артефакты предыдущего прогона (режим force) для сравнения.
Сводка по модулям проекта дописывается в results_duration/metrics.csv.