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

## Этап 2: next_tower — предсказание следующей башни

Модель предсказывает, в какую башню (cell tower) пользователь переключится
в следующей сессии. Пайплайн: `src/next_tower.py`, конфиг: `configs/default.yaml`.

### Результаты (полный датасет: 6 950 877 сессий, test-сплит)

| Модель         | hit@1 | hit@3 | hit@5 | mrr@5 | hit@3 (changed) |
|----------------|-------|-------|-------|-------|-----------------|
| current_tower  | 0.656 | 0.659 | 0.660 | 0.672 | 0.007           |
| user_top       | 0.438 | 0.691 | 0.768 | 0.585 | 0.494           |
| markov         | 0.602 | 0.730 | 0.778 | 0.684 | 0.250           |
| **ranker**     | **0.661** | **0.834** | **0.875** | **0.755** | **0.519** |

- `all` — все evaluable-запросы test-сплита (904 493); `changed` — только сессии
  со сменой башни (310 962), самая честная метрика: current_tower здесь по
  определению не работает.
- candidate_recall = 0.935: правильная башня попадает в шорт-лист из 30
  кандидатов в 93,5% случаев.
- Ranker (CatBoost, QueryRMSE, 400 итераций) обучается на сигналах бейслайнов
  + временных фичей и обгоняет каждый бейслайн по отдельности.

### Важные заметки для следующих участников

1. **Память.** Полный прогон на машине с ~8 ГБ RAM падал по OOM из-за
   дефолтных dtype'ов pandas. В `next_tower.py` после `read_parquet` строки
   кастуются в `category`, float'ы — в `float32` (df: 4–5 GiB → 0.47 GiB).
   Не убирай этот блок. Дополнительно добавлен своп 6G (`/swapfile`).
2. **Время прогона.** Полный прогон: ~54 мин (24 мин обучение ranker'а,
   29 мин инференс). Smoke-прогон на сэмпле даёт hit@3 = 0.813 против 0.834
   на полном — согласуется, сэмпл-прокол валиден.
3. **Вывод результатов.** Полный прогон пишет в `results_next_tower/`,
   smoke — в `results_nt_smoke/` (не коммитятся). Метрики полного прогона:
   `results_next_tower/next_tower_metrics.csv`, параметры прогона —
   `run_manifest.json` (сплиты 2014-06-01 / 2014-10-01 / 2014-11-01,
   seed 42).
4. **Известный узкий участок.** hit@1 на сценарии `changed`: user_top даёт
   0.226 против 0.041 у ranker'а. Ranker силён в глубине шорт-листа, а не на
   первой позиции. Направление для улучшения: блендинг score'а ranker'а с
   частотой башни пользователя.
5. **Воспроизведение:** `python -u -m src.next_tower --config configs/default.yaml`

