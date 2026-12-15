"""src/next_tower.py — Участник 2. Прогноз следующей точки подключения

Ключевые принципы (ТЗ, разделы 4 и 5):
- Момент прогноза s_cur = start_ts текущей сессии; используются только события
  с start_ts < s_cur.
- Цель: tower_id строго следующей (по времени старта) сессии пользователя.
  Если у следующей сессии нет координат — пример не оценивается
  («А -> неизвестно -> Б»: подставлять Б в качестве ответа нельзя).
- Разрыв между сессиями больше next_tower.max_gap_hours — пример исключается.
- Последняя сессия пользователя цели не имеет и не оценивается.
- Кандидаты в eval генерируются без знания ответа; candidate recall считается
  на всём оценимом наборе.
- Базовые методы: current_tower, user_top, сглаженный Markov с backoff.
- Модель: CatBoostRanker (группа = session_id). Выбор модели — по val_select
  (16-31 октября), финальные метрики — ноябрьский holdout.
- Повтор текущей точки — полноценный правильный ответ (scenario repeated).

Режим drop исключает из обучения запросы без цели в естественном списке.
При оценке промахи генератора сохраняются. END применяется только для
ретроспективного отбора непересекающихся сессий. В признаки он не входит.

Выгрузки (ТЗ):
- results_next_tower/next_tower_predictions.parquet:
  session_id, prediction_ts, rank, predicted_tower_id, score (top-5, ноябрь).
- metrics.csv — общий файл команды, атомарный upsert (task=next_tower).
- results_next_tower/run_manifest.json — манифест запуска.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    from scipy.spatial import cKDTree
    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    cKDTree = None
    _HAVE_SCIPY = False

try:
    from catboost import CatBoostRanker, Pool
    _HAVE_CATBOOST = True
except ImportError:  # pragma: no cover
    CatBoostRanker = None
    Pool = None
    _HAVE_CATBOOST = False

EARTH_R_KM = 6371.0088
EMPTY_COUNTER = Counter()
EMPTY_TUPLE: tuple = ()
EMPTY_FROZENSET = frozenset()
LARGE_AGE_H = 1.0e5
UNSEEN_RANK = 1.0e9
NS_PER_HOUR = 3_600_000_000_000  # int64 наносекунды в часе

# Порог числа вышек, до которого строим полную матрицу расстояний (float32).
# 6000 вышек -> ~144 МБ, быстрее любого кеша; выше — fallback на ленивый кеш.
DIST_MATRIX_MAX_TOWERS = 6000

FEATURES = [
    "is_current", "user_count", "user_share", "user_hour_count", "user_dow_count",
    "user_trans_count", "recency_hours", "recency_score", "glob_count", "glob_share",
    "glob_rank", "slot_count", "trans_count", "trans_prob", "dist_km", "is_neighbor",
    "hour", "dow", "is_weekend", "user_total_known", "gap_since_prev_hours",
]
FIDX = {name: i for i, name in enumerate(FEATURES)}

NT_DEFAULTS = {
    "max_candidates": 40, "user_top_k": 10, "personal_trans_top_k": 10,
    "markov_top_k": 10, "slot_top_k": 10, "global_top_k": 10, "neighbor_top_k": 8,
    "recent_k": 5, "recency_tau_hours": 168.0, "max_gap_hours": 48.0,
    "slot_minutes": 15, "markov_alpha": 1.0, "min_user_history": 3,
    "train_query_sample": 60000, "eval_chunk_queries": 40000,
    "val_select_start": "2014-10-16",
    # Режим включения цели в train-кандидаты:
    #   "force" — цель добавляется принудительно (старое поведение, сдвиг распределения);
    #   "drop"  — запросы, где цель не влезла в естественный шорт-лист, исключаются
    #             из train;
    #   "off"   — без подмешивания и без отбрасывания (группы без позитива остаются).
    "train_include_target": "drop",
    # Отбор оцениваемых пар
    "filter_touches_gap": True,   # исключать пары с end_ts(cur) > start_ts(next) — аномальный зазор
    "filter_right_edge": True,    # в eval исключать сессии, пересекающие правую границу периода
    "save_model": True,           # сохранять ranker.cbm + feature importance
    "baselines": ["current_tower", "user_top", "markov"],
    "ranker": {"enabled": True, "loss_function": "QueryRMSE", "iterations": 400,
               "depth": 6, "learning_rate": 0.1, "random_seed": 42,
               # пробуем YetiRank (оптимизирует порядок,
               # а не регрессию) — меняется одной строкой в конфиге:
               # ranker: {loss_function: YetiRank}
               "train_include_target": None},
}
PATH_DEFAULTS = {
    "data_dir": "data",
    "sessions": "data/sessions.parquet",
    "towers": "data/towers.parquet",
    "out_dir": "results_next_tower",
    "metrics_csv": "results_duration/metrics.csv",
}
SPLIT_DEFAULTS = {"train_start": "2014-06-01", "train_end": "2014-10-01",
                  "val_end": "2014-11-01", "test_end": "2014-12-01"}

METRIC_COLS = ["task", "split", "scenario", "model", "metric", "value",
               "n_evaluable", "n_total", "seed", "train_seconds", "inference_seconds"]
PRED_COLS = ["session_id", "prediction_ts", "rank", "predicted_tower_id", "score"]


def load_config(path):
    if not path or not os.path.exists(path):
        return {}
    from src.prepare_data import load_config as _load_cfg

    return _load_cfg(path)


def _norm_target_mode(v):
    """True -> 'force', False -> 'off', строка — как есть (force/drop/off)."""
    if isinstance(v, bool):
        return "force" if v else "off"
    if v in ("force", "drop", "off"):
        return v
    raise ValueError("train_include_target must be force|drop|off (or bool), got %r" % (v,))


def resolve_cfg(cfg):
    ntc = dict(NT_DEFAULTS)
    ntc["ranker"] = dict(NT_DEFAULTS["ranker"])
    for k, v in (cfg.get("next_tower") or {}).items():
        if k == "ranker" and isinstance(v, dict):
            ntc["ranker"].update(v)
        else:
            ntc[k] = v
    # Нормализация train_include_target: он может жить и в next_tower, и в ranker
    if ntc["ranker"].get("train_include_target") is not None:
        ntc["train_include_target"] = ntc["ranker"]["train_include_target"]
    ntc["train_include_target"] = _norm_target_mode(ntc["train_include_target"])
    paths = dict(PATH_DEFAULTS)
    paths.update(cfg.get("paths") or {})
    split = dict(SPLIT_DEFAULTS)
    raw_split = cfg.get("splits") or cfg.get("split") or {}  # в yaml секция 'splits'
    split.update(raw_split)
    # Совместимость с именованием ключей в configs/default.yaml (val_start/test_start/end)
    if "train_end" not in raw_split and "val_start" in raw_split:
        split["train_end"] = raw_split["val_start"]
    if "val_end" not in raw_split and "test_start" in raw_split:
        split["val_end"] = raw_split["test_start"]
    if "test_end" not in raw_split and "end" in raw_split:
        split["test_end"] = raw_split["end"]
    # val_select_start может жить как в next_tower, так и в splits — берём с приоритетом
    ntc["val_select_start"] = split.get("val_select_start", ntc["val_select_start"])
    return ntc, paths, split


def slot_of(ts, slot_minutes=15):
    return (ts.hour * 60 + ts.minute) // slot_minutes


def haversine_km_scalar(lat1, lon1, lat2, lon2):
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(a)))


@dataclass
class TrainGlobals:
    tower_pop: Counter
    slot_pop: dict
    markov: dict
    markov_total: dict
    catalog: set
    train_users: set
    global_rank: dict
    global_top: list
    neighbors: dict
    neighbor_set: dict
    tower_pos: dict
    total_events: int
    n_catalog: int
    dist_matrix: np.ndarray = None      # float32 [n_towers, n_towers], км
    tower_index: dict = None            # tower_id -> строка матрицы
    _dist_cache: dict = field(default_factory=dict)

    def dist_km(self, a, b):
        M, idx = self.dist_matrix, self.tower_index
        if M is not None:
            ia = idx.get(a)
            ib = idx.get(b)
            if ia is None or ib is None:
                return -1.0
            return float(M[ia, ib])
        key = (a, b)
        d = self._dist_cache.get(key)
        if d is None:
            if len(self._dist_cache) > 3_000_000:
                self._dist_cache.clear()  # страховка от OOM: 3 млн пар ~ сотни МБ
            pa = self.tower_pos.get(a)
            pb = self.tower_pos.get(b)
            if pa is None or pb is None:
                d = -1.0
            else:
                d = haversine_km_scalar(pa[0], pa[1], pb[0], pb[1])
            self._dist_cache[key] = d
        return d


def _build_dist_matrix(tower_ids, tower_pos):
    """Полная матрица попарных расстояний (км), float32. Векторизованно."""
    n = len(tower_ids)
    if n == 0 or n > DIST_MATRIX_MAX_TOWERS:
        return None, None
    la = np.radians(np.array([tower_pos[t][0] for t in tower_ids], dtype=np.float64))
    lo = np.radians(np.array([tower_pos[t][1] for t in tower_ids], dtype=np.float64))
    x = np.cos(la) * np.cos(lo)
    y = np.cos(la) * np.sin(lo)
    z = np.sin(la)
    unit = np.stack([x, y, z], axis=1)
    # косинус угла между всеми парами
    cosang = unit @ unit.T
    cosang = np.clip(cosang, -1.0, 1.0)
    ang = 2.0 * np.arcsin(np.clip(np.sqrt((1.0 - cosang) / 2.0), 0.0, 1.0))
    M = (EARTH_R_KM * ang).astype(np.float32)
    idx = {t: i for i, t in enumerate(tower_ids)}
    return M, idx


def build_train_globals(train_df, towers_df, ntc, *, before=None):
    """Глобальные словари и граф переходов. Строятся только по train-периоду.
    Персональная история обновляется на лету в UserState по мере прохода по
    val/test. Markov-переходы — строго между соседними сессиями пользователя."""
    # Slice before counting, shifting or constructing the spatial catalogue.
    if before is not None:
        train_df = train_df.loc[train_df["start_ts"] < before,
                                ["user_id", "session_id", "start_ts", "tower_id"]]
    known = train_df[train_df["tower_id"].notna()]
    tower_pop = Counter(known["tower_id"].to_numpy())
    slot_minutes = int(ntc["slot_minutes"])
    slot_pop = defaultdict(Counter)
    if len(known):
        hours = known["start_ts"].dt.hour.to_numpy()
        minutes = known["start_ts"].dt.minute.to_numpy()
        slots = (hours * 60 + minutes) // slot_minutes
        for s, t in zip(slots, known["tower_id"].to_numpy()):
            slot_pop[int(s)][t] += 1
    full = train_df.sort_values(["user_id", "start_ts", "session_id"], kind="mergesort")
    prev_t = full.groupby("user_id", sort=False, observed=True)["tower_id"].shift(1)
    mask = full["tower_id"].notna() & prev_t.notna()
    markov = defaultdict(Counter)
    if mask.any():
        for s, t in zip(prev_t[mask].to_numpy(), full.loc[mask, "tower_id"].to_numpy()):
            markov[s][t] += 1
    markov_total = {s: sum(c.values()) for s, c in markov.items()}
    catalog = set(tower_pop)
    train_users = set(known["user_id"].unique()) if len(known) else set()
    order = [t for t, _ in tower_pop.most_common()]
    global_rank = {t: i for i, t in enumerate(order)}
    global_top = order[: int(ntc["global_top_k"])]

    neighbors, neighbor_set, tower_pos = {}, {}, {}
    dist_matrix, tower_index = None, None
    if towers_df is not None and len(towers_df):
        # Строго ограничиваем справочник станций каталогом, известным на момент обучения (train)
        tv = towers_df.dropna(subset=["lat", "lon"])
        tv = tv[tv["tower_id"].isin(catalog)]
        for t, la, lo in zip(tv["tower_id"].to_numpy(), tv["lat"].to_numpy(), tv["lon"].to_numpy()):
            tower_pos[t] = (float(la), float(lo))
        # Sparse training snapshots use dist_km's lazy cache instead of N² matrices.
        if before is None:
            dist_matrix, tower_index = _build_dist_matrix(list(tower_pos), tower_pos)
        if _HAVE_SCIPY and len(tv) > 1 and int(ntc["neighbor_top_k"]) > 0:
            la = np.radians(tv["lat"].to_numpy(dtype=float))
            lo = np.radians(tv["lon"].to_numpy(dtype=float))
            unit = np.stack([np.cos(la) * np.cos(lo),
                             np.cos(la) * np.sin(lo),
                             np.sin(la)], axis=1)
            tree = cKDTree(unit)
            k = min(int(ntc["neighbor_top_k"]) + 1, len(tv))
            dd, ii = tree.query(unit, k=k)
            ids = tv["tower_id"].to_numpy()
            for r in range(len(tv)):
                t0 = ids[r]
                lst = []
                for c in range(k):
                    j = int(ii[r][c])
                    if j == r:
                        continue
                    chord = float(dd[r][c])
                    ang = 2.0 * math.asin(min(1.0, chord / 2.0))
                    lst.append((ids[j], EARTH_R_KM * ang))
                    if len(lst) >= int(ntc["neighbor_top_k"]):
                        break
                neighbors[t0] = tuple(lst)
                neighbor_set[t0] = frozenset(t for t, _ in lst)
    return TrainGlobals(
        tower_pop=tower_pop, slot_pop=slot_pop, markov=markov,
        markov_total=markov_total, catalog=catalog, train_users=train_users,
        global_rank=global_rank, global_top=global_top,
        neighbors=neighbors, neighbor_set=neighbor_set, tower_pos=tower_pos,
        total_events=int(sum(tower_pop.values())), n_catalog=len(catalog),
        dist_matrix=dist_matrix, tower_index=tower_index,
    )


class UserState:
    __slots__ = ("counts", "hour_c", "dow_c", "last_visit", "trans",
                 "total_known", "prev_known", "prev_ts", "recent")

    def __init__(self, recent_maxlen=5):
        self.counts = Counter()
        self.hour_c = defaultdict(Counter)
        self.dow_c = defaultdict(Counter)
        self.last_visit = {}
        self.trans = defaultdict(Counter)
        self.total_known = 0
        self.prev_known = None
        self.prev_ts = None   # int64 нс — start_ts последнего известного события
        self.recent = deque(maxlen=max(1, int(recent_maxlen)))

    def add(self, t, ts_ns, hour, dow):
        """Добавить событие в личную историю. Вызывается после обработки всех
        запросов данного момента времени. t=None сбрасывает prev_known."""
        if t is None:
            self.prev_known = None
            return
        self.counts[t] += 1
        self.hour_c[hour][t] += 1
        self.dow_c[dow][t] += 1
        self.last_visit[t] = ts_ns
        if self.prev_known is not None:
            self.trans[self.prev_known][t] += 1
        self.prev_known = t
        self.prev_ts = ts_ns
        self.recent.append(t)
        self.total_known += 1


def _inc(stats, key):
    if stats is not None:
        stats[key] = stats.get(key, 0) + 1


def _sample_hit(session_id, rate):
    h = hashlib.md5(str(session_id).encode("utf-8")).digest()
    return (int.from_bytes(h[:4], "little") / 2 ** 32) < rate


def collect_candidates(cur, state, G, ntc, slot, target_hint=None):
    """Шорт-лист кандидатов (retrieval-ступень). Источники в порядке убывания
    личного сигнала: текущая -> личный топ -> личные переходы -> markov ->
    слот -> глобальный топ -> гео-соседи -> недавние.
    target_hint подмешивает истинную цель только в train-режиме "force"."""
    cand, seen = [], set()

    def add(t):
        if t is None or t in seen:
            return
        seen.add(t)
        cand.append(t)

    if cur is not None:
        add(cur)
    for t, _ in state.counts.most_common(int(ntc["user_top_k"])):
        add(t)
    if cur is not None:
        for t, _ in state.trans.get(cur, EMPTY_COUNTER).most_common(int(ntc["personal_trans_top_k"])):
            add(t)
        for t, _ in G.markov.get(cur, EMPTY_COUNTER).most_common(int(ntc["markov_top_k"])):
            add(t)
    for t, _ in G.slot_pop.get(slot, EMPTY_COUNTER).most_common(int(ntc["slot_top_k"])):
        add(t)
    for t in G.global_top[: int(ntc["global_top_k"])]:
        add(t)
    for t, _ in list(G.neighbors.get(cur, EMPTY_TUPLE))[: int(ntc["neighbor_top_k"])]:
        add(t)
    for t in state.recent:
        add(t)
    cap = int(ntc["max_candidates"])
    if len(cand) > cap:
        cand = cand[:cap]
    if target_hint is not None and target_hint not in cand:
        if cap > 0 and len(cand) >= cap:
            cand[-1] = target_hint
        else:
            cand.append(target_hint)
    return cand


def cand_features(cur, cand, ts_ns, hour, slot, dow, state, G, ntc, ctx):
    """21 признак одного кандидата. Глобальные статистики вычислены по train.
    ctx — хойстнутые на уровень запроса lookup'ы (словари, не меняющиеся
    внутри одного запроса), чтобы не дёргать dict.get на каждый кандидат."""
    (slot_c, trans_state_cur, markov_cur, markov_total_cur, neighbor_set_cur,
     tower_pop_get, global_rank_get, total_events, n_catalog, alpha, tau,
     dist_fn, hour_c, dow_c) = ctx
    tot = state.total_known or 1
    lv = state.last_visit.get(cand)
    age = LARGE_AGE_H if lv is None else min((ts_ns - lv) / NS_PER_HOUR, LARGE_AGE_H)
    uc = state.counts.get(cand, 0)
    tc = markov_cur.get(cand, 0)
    gap_h = LARGE_AGE_H if state.prev_ts is None else min(
        (ts_ns - state.prev_ts) / NS_PER_HOUR, LARGE_AGE_H)
    return (
        1.0 if cand == cur else 0.0,
        float(uc),
        uc / tot,
        float(hour_c.get(cand, 0)),
        float(dow_c.get(cand, 0)),
        float(trans_state_cur.get(cand, 0)),
        age,
        math.exp(-age / tau),
        float(tower_pop_get(cand, 0)),
        tower_pop_get(cand, 0) / max(1, total_events),
        float(global_rank_get(cand, UNSEEN_RANK)),
        float(slot_c.get(cand, 0)),
        float(tc),
        (tc + alpha) / (markov_total_cur + alpha * max(1, n_catalog)),
        dist_fn(cur, cand),
        1.0 if cand in neighbor_set_cur else 0.0,
        float(hour),
        float(dow),
        1.0 if dow >= 5 else 0.0,
        float(state.total_known),
        gap_h,
    )


def iter_user_queries(df, G, ntc, p_start, p_end, mode, sample_rate=0.0, stats=None):
    """Генератор оценимых запросов в [p_start, p_end).

    mode='train': режим train_include_target управляет подмешиванием цели:
      force — цель добавляется принудительно; группы без цели отбрасываются;
      drop  — запросы, где генератор сам не нашёл цель, отбрасываются
              из обучения;
      off   — без подмешивания (группы без позитива остаются).
    mode='eval': цель не подмешивается. Признаки строго причинные.
    Векторизовано: numpy-массивы вместо itertuples."""
    train_mode = (mode == "train")
    target_mode = ntc["train_include_target"] if train_mode else "off"
    max_gap_ns = np.timedelta64(int(pd.Timedelta(hours=float(ntc["max_gap_hours"])).value), "ns")
    min_hist = int(ntc["min_user_history"])
    slot_minutes = int(ntc["slot_minutes"])
    filter_gap = bool(ntc.get("filter_touches_gap", True))
    filter_edge = bool(ntc.get("filter_right_edge", True)) and not train_mode
    p_start64 = np.datetime64(pd.Timestamp(p_start))
    p_end64 = np.datetime64(pd.Timestamp(p_end))
    has_end = "end_ts" in df.columns

    if train_mode:
        # Only static coordinates are reused. Each snapshot filters them to
        # stations already observed strictly before its block.
        coords = pd.DataFrame(
            [(t, *xy) for t, xy in G.tower_pos.items()],
            columns=["tower_id", "lat", "lon"],
        )
        snapshots = {}
        week = np.timedelta64(7, "D")

    for user, sub in df.groupby("user_id", sort=False, observed=True):
        if not len(sub):
            continue
        sub = sub.sort_values(["start_ts", "session_id"], kind="mergesort")
        n = len(sub)
        ts = sub["start_ts"].to_numpy(dtype="datetime64[ns]")
        sid = sub["session_id"].to_numpy()
        twr = sub["tower_id"].to_numpy()
        has = sub["has_location"].to_numpy(dtype=bool)
        end = sub["end_ts"].to_numpy(dtype="datetime64[ns]") if has_end else None
        hour_arr = sub["start_ts"].dt.hour.to_numpy()
        dow_arr = sub["start_ts"].dt.dayofweek.to_numpy()
        slot_arr = (hour_arr * 60 + sub["start_ts"].dt.minute.to_numpy()) // slot_minutes
        # «следующая» сессия с каскадом одновременных стартов
        nt = np.empty(n, dtype="datetime64[ns]")
        nt[:-1] = ts[1:]
        nt[-1] = np.datetime64("NaT", "ns")
        nt_tw = np.empty(n, dtype=object)
        nt_tw[:-1] = twr[1:]
        nt_tw[-1] = None
        for i in range(n - 2, -1, -1):
            if nt[i] == ts[i]:
                nt[i] = nt[i + 1]
                nt_tw[i] = nt_tw[i + 1]
        gap_or_edge = np.zeros(n, dtype=bool)
        for flag in ("touches_suspected_gap", "in_right_truncated_edge"):
            if flag in sub:
                gap_or_edge |= sub[flag].fillna(False).to_numpy(dtype=bool)
        state = UserState(recent_maxlen=int(ntc["recent_k"]))
        i = 0
        while i < n:
            ts_i = ts[i]
            j = i
            while j < n and ts[j] == ts_i:
                j += 1
            if p_start64 <= ts_i < p_end64:
                hour = int(hour_arr[i])
                slot = int(slot_arr[i])
                dow = int(dow_arr[i])
                ts_i_ns = int(ts_i.astype("int64"))
                # хойстинг: lookup'ы, одинаковые для всех кандидатов запроса
                hour_c = state.hour_c.get(hour, EMPTY_COUNTER)
                dow_c = state.dow_c.get(dow, EMPTY_COUNTER)
                for k in range(i, j):
                    cur = twr[k] if has[k] else None
                    if cur is None:
                        _inc(stats, "cur_unknown")
                        continue
                    n_ts_v = nt[k]
                    if np.isnat(n_ts_v):
                        _inc(stats, "no_next")
                        continue
                    if n_ts_v >= p_end64:
                        _inc(stats, "target_crosses_split")
                        continue
                    if (n_ts_v - ts_i) > max_gap_ns:
                        _inc(stats, "gap_too_long")
                        continue
                    tgt = nt_tw[k]
                    if pd.isna(tgt):
                        _inc(stats, "next_unknown")
                        continue
                    if filter_gap and end is not None:
                        e = end[k]
                        if not np.isnat(e) and n_ts_v < e:
                            # end_ts текущей сессии позже старта следующей —
                            # исключаем пересечение в этом сценарии
                            _inc(stats, "negative_gap")
                            continue
                    if filter_edge and end is not None:
                        e = end[k]
                        if not np.isnat(e) and e > p_end64:
                            # сессия пересекает правую границу периода —
                            # её «следующая» усечена границей сплита, а не поведением
                            _inc(stats, "cur_crosses_edge")
                            continue
                    if sample_rate > 0 and not _sample_hit(sid[k], sample_rate):
                        _inc(stats, "not_sampled")
                        continue
                    if train_mode:
                        block = int((ts_i - p_start64) // week)
                        if block not in snapshots:
                            cutoff = pd.Timestamp(p_start64 + block * week)
                            snapshots[block] = build_train_globals(df, coords, ntc, before=cutoff)
                        G = snapshots[block]
                    trans_state_cur = state.trans.get(cur, EMPTY_COUNTER)
                    markov_cur = G.markov.get(cur, EMPTY_COUNTER)
                    markov_total_cur = G.markov_total.get(cur, 0)
                    neighbor_set_cur = G.neighbor_set.get(cur, EMPTY_FROZENSET)
                    ctx = (G.slot_pop.get(slot, EMPTY_COUNTER), trans_state_cur,
                           markov_cur, markov_total_cur, neighbor_set_cur,
                           G.tower_pop.get, G.global_rank.get,
                           G.total_events, G.n_catalog,
                           float(ntc["markov_alpha"]), float(ntc["recency_tau_hours"]),
                           G.dist_km, hour_c, dow_c)
                    if train_mode:
                        if target_mode == "force":
                            cands = collect_candidates(cur, state, G, ntc, slot, target_hint=tgt)
                            if cands is None or tgt not in cands:
                                _inc(stats, "train_target_outside_candidates")
                                continue
                        elif target_mode == "drop":
                            cands = collect_candidates(cur, state, G, ntc, slot)
                            if cands is None or tgt not in cands:
                                _inc(stats, "train_target_dropped")
                                continue
                        else:  # off
                            cands = collect_candidates(cur, state, G, ntc, slot)
                            if cands is None:
                                continue
                    else:
                        cands = collect_candidates(cur, state, G, ntc, slot)
                    if not cands:
                        continue
                    q = {
                        "session_id": sid[k],
                        "user_id": user,
                        "prediction_ts": ts_i,
                        "cur": cur,
                        "target": tgt,
                        "hour": hour,
                        "slot": slot,
                        "dow": dow,
                        "cold": bool(state.total_known < min_hist),
                        "hist_total": int(state.total_known),
                        "in_gap_or_edge": bool(gap_or_edge[k]),
                    }
                    feats = [cand_features(cur, c, ts_i_ns, hour, slot, dow,
                                           state, G, ntc, ctx) for c in cands]
                    yield q, cands, feats
            # раскрытие истории — строго после обработки запросов этого момента
            for k in range(i, j):
                t = twr[k] if has[k] else None
                state.add(t, int(ts[k].astype("int64")), int(hour_arr[k]), int(dow_arr[k]))
            i = j


def baseline_order(name, cands, feats, cur):
    """Скоринг бейслайнов поверх одного списка кандидатов — сравнение честное:
    различия только в порядке, а не в наборе кандидатов."""
    if name == "current_tower":
        scores = [f[FIDX["is_current"]] for f in feats]
        tie = [f[FIDX["glob_count"]] for f in feats]
    elif name == "user_top":
        scores = [f[FIDX["user_count"]] for f in feats]
        tie = [f[FIDX["glob_count"]] for f in feats]
    elif name == "markov":
        scores = []
        for f in feats:
            if f[FIDX["trans_count"]] > 0:
                scores.append(f[FIDX["trans_prob"]])
            elif f[FIDX["user_count"]] > 0:
                scores.append(f[FIDX["user_share"]])
            else:
                scores.append(f[FIDX["glob_share"]])
        tie = [f[FIDX["glob_count"]] for f in feats]
    else:
        raise ValueError("unknown baseline: %s" % name)
    order = sorted(range(len(cands)), key=lambda i: (-scores[i], -tie[i], i))
    return order, scores


def _acc_add(d, q, pos, n_cands, in_cand):
    d["n"] += 1
    d["in_cand"] += in_cand
    if pos is not None:
        if pos == 0:
            d["hit1"] += 1
        if pos < 3:
            d["hit3"] += 1
        if pos < 5:
            d["hit5"] += 1
            d["rr"] += 1.0 / (pos + 1)  # mrr@5: обратный ранг только в пределах @5


def _acc_empty():
    return defaultdict(lambda: {"n": 0, "hit1": 0, "hit3": 0, "hit5": 0,
                                "rr": 0.0, "in_cand": 0})


def _process_chunk(chunk, G, acc, split_name, models, ranker_model,
                   pred_model=None, pred_rows=None):
    scen_cache = {}

    def record(model, q, cands, order, scores, scens):
        pos = None
        for r, i in enumerate(order):
            if cands[i] == q["target"]:
                pos = r
                break
        in_cand = int(pos is not None)
        d = acc[split_name][model]
        for s in scens:
            _acc_add(d[s], q, pos, len(cands), in_cand)

    rank_rows, rank_meta = [], []
    for q, cands, feats in chunk:
        key = (q["target"] == q["cur"], q["cold"], q.get("in_gap_or_edge", False), q["target"] in G.catalog)
        scens = scen_cache.get(key)
        if scens is None:
            scens = ["all", ("repeated" if q["target"] == q["cur"] else "changed")]
            if q["cold"]:
                scens.append("cold")
            if q["target"] in G.catalog:
                scens.append("known_only")
            if not q.get("in_gap_or_edge", False):
                scens.append("excl_gap_edge")
            scen_cache[key] = scens
        for m in models:
            if m == "ranker":
                continue
            order, scores = baseline_order(m, cands, feats, q["cur"])
            record(m, q, cands, order, scores, scens)
            if pred_rows is not None and pred_model == m:
                for rk, i in enumerate(order[:5], start=1):
                    pred_rows.append((q["session_id"], q["prediction_ts"], rk,
                                      cands[i], float(scores[i])))
        if ranker_model is not None:
            rank_rows.extend(feats)
            rank_meta.append((q, cands, feats, scens))
    if rank_meta:
        X = np.asarray(rank_rows, dtype=np.float32)
        scores_all = ranker_model.predict(X)
        off = 0
        for q, cands, feats, scens in rank_meta:
            m = len(cands)
            sc = scores_all[off:off + m]
            off += m
            order = sorted(range(m), key=lambda i: (-float(sc[i]), i))
            record("ranker", q, cands, order, sc, scens)
            if pred_rows is not None and pred_model == "ranker":
                for rk, i in enumerate(order[:5], start=1):
                    pred_rows.append((q["session_id"], q["prediction_ts"], rk,
                                      cands[i], float(sc[i])))


def train_ranker(df, G, ntc, train_start, train_end):
    t0 = time.time()
    n_train_sessions = int(((df["start_ts"] >= train_start) & (df["start_ts"] < train_end)
                            & df["tower_id"].notna()).sum())
    rate = 0.0
    if int(ntc["train_query_sample"]) > 0 and n_train_sessions > 0:
        rate = min(1.0, int(ntc["train_query_sample"]) / n_train_sessions)
    X_rows, y_rows, g_rows = [], [], []
    stats = defaultdict(int)
    for q, cands, feats in iter_user_queries(df, G, ntc, train_start, train_end,
                                             "train", sample_rate=rate, stats=stats):
        X_rows.extend(feats)
        y_rows.extend(1.0 if c == q["target"] else 0.0 for c in cands)
        g_rows.append(len(cands))
    if not X_rows:
        return None, dict(stats), time.time() - t0, None
    X = np.asarray(X_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=np.float32)
    g = np.repeat(np.arange(len(g_rows), dtype=np.int64), g_rows)
    rk = ntc["ranker"]
    model = CatBoostRanker(
        iterations=int(rk["iterations"]), depth=int(rk["depth"]),
        learning_rate=float(rk["learning_rate"]), loss_function=rk["loss_function"],
        random_seed=int(rk["random_seed"]), verbose=False, allow_writing_files=False,
    )
    model.fit(Pool(X, label=y, group_id=g, feature_names=FEATURES))
    stats["train_rows"] = len(X)
    stats["train_groups"] = len(g_rows)
    return model, dict(stats), time.time() - t0, X[:256].copy()


def save_ranker_artifacts(
    model,
    x_verify: np.ndarray | None,
    out_dir: str,
    ntc: dict,
    split: dict,
    g_obj: TrainGlobals,
    seed: int,
) -> dict:
    """Сохраняет обученный CatBoostRanker (.cbm), важности признаков, метаданные
    и проверяет эквивалентность прогнозов до сохранения и после загрузки."""
    import catboost
    import sys

    cbm_path = os.path.join(out_dir, "catboost_ranker.cbm")
    model.save_model(cbm_path)

    reloaded = CatBoostRanker()
    reloaded.load_model(cbm_path)
    max_diff = 0.0
    if x_verify is not None and len(x_verify):
        p_before = model.predict(x_verify)
        p_after = reloaded.predict(x_verify)
        max_diff = float(np.max(np.abs(p_before - p_after)))
        assert max_diff < 1e-6, f"Несовпадение прогнозов до/после сохранения модели: {max_diff}"

    try:
        imp_vals = model.get_feature_importance(type="PredictionValuesChange")
    except (ValueError, RuntimeError, catboost.CatBoostError):
        imp_vals = np.zeros(len(FEATURES), dtype=float)
    imp_df = pd.DataFrame({"feature": FEATURES, "importance": [float(v) for v in imp_vals]}).sort_values(
        "importance", ascending=False
    )
    imp_path = os.path.join(out_dir, "feature_importance.csv")
    imp_df.to_csv(imp_path, index=False)

    meta = {
        "model_file": "catboost_ranker.cbm",
        "feature_importance_file": "feature_importance.csv",
        "features": list(FEATURES),
        "n_features": len(FEATURES),
        "seed": seed,
        "train_catalog_size": int(g_obj.n_catalog),
        "train_events_total": int(g_obj.total_events),
        "train_users_count": int(len(g_obj.train_users)),
        "save_load_max_abs_diff": max_diff,
        "save_load_verified": bool(max_diff < 1e-6),
        "library_versions": {
            "python": sys.version.split()[0],
            "catboost": catboost.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "split": {k: str(v) for k, v in split.items()},
        "candidate_config": {k: v for k, v in ntc.items() if k != "ranker"},
        "ranker_config": dict(ntc["ranker"]),
        "top_features": imp_df.head(10).to_dict(orient="records"),
    }
    meta_path = os.path.join(out_dir, "model_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    return meta


def run(config_path="configs/default.yaml", sessions_path=None, out_dir=None,
        sample_users=None, skip_ranker=False, max_eval_queries=None, save_model_only=False):
    t_start = time.time()
    cfg = load_config(config_path)
    ntc, paths, split = resolve_cfg(cfg)
    sessions_path = sessions_path or paths["sessions"]
    out_dir = out_dir or paths["out_dir"]
    metrics_csv = paths["metrics_csv"]
    os.makedirs(out_dir, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    if cfg:
        ntc["ranker"]["random_seed"] = seed

    df = pd.read_parquet(sessions_path)
    for _c in df.columns:
        if _c in ("user_id", "source_file", "split"):
            df[_c] = df[_c].astype("category")
        elif pd.api.types.is_float_dtype(df[_c]):
            df[_c] = df[_c].astype("float32")
    print(f"[next_tower] sessions: {len(df):,} rows, mem={df.memory_usage(deep=True).sum()/2**30:.2f} GiB", flush=True)
    for _col in ("start_ts", "end_ts"):
        if _col in df.columns and df[_col].dt.tz is not None:
            df[_col] = df[_col].dt.tz_localize(None)
    df["start_ts"] = pd.to_datetime(df["start_ts"])
    if "end_ts" in df.columns:
        df["end_ts"] = pd.to_datetime(df["end_ts"])

    if sample_users:
        uids = sorted(df["user_id"].astype(str).unique(),
                      key=lambda u: hashlib.md5(u.encode("utf-8")).hexdigest())
        keep = set(uids[:int(sample_users)])
        df = df[df["user_id"].astype(str).isin(keep)].reset_index(drop=True)

    towers_path = paths["towers"]
    towers_df = pd.read_parquet(towers_path) if os.path.exists(towers_path) else None

    train_start = pd.Timestamp(split["train_start"])
    train_end = pd.Timestamp(split["train_end"])
    val_end = pd.Timestamp(split["val_end"])
    test_end = pd.Timestamp(split["test_end"])
    val_select_start = pd.Timestamp(ntc["val_select_start"])

    G = build_train_globals(df[df["start_ts"] < train_end], towers_df, ntc)

    ranker_model = None
    train_seconds = 0.0
    train_stats = {}
    ranker_meta = None
    if ntc["ranker"].get("enabled", True) and not skip_ranker:
        if _HAVE_CATBOOST:
            train_only_df = df[df["start_ts"] < train_end]
            ranker_model, train_stats, train_seconds, x_verify = train_ranker(
                train_only_df, G, ntc, train_start, train_end)
            if ranker_model is not None and ntc["save_model"]:
                ranker_meta = save_ranker_artifacts(
                    ranker_model, x_verify, out_dir, ntc, split, G, seed
                )
        else:
            print("[next_tower] catboost недоступен — остаются только baseline-модели")

    if save_model_only:
        return {"ranker_trained": ranker_model is not None, "train_seconds": round(train_seconds, 2), "model_metadata": ranker_meta}

    models = list(ntc["baselines"])
    if ranker_model is not None:
        models.append("ranker")

    eval_splits = []
    if val_select_start > train_end:
        eval_splits.append(("tuning", train_end, val_select_start))
    if val_end > val_select_start:
        eval_splits.append(("val_select", val_select_start, val_end))
    if test_end > val_end:
        eval_splits.append(("test", val_end, test_end))

    acc = {}
    chosen_holder = {"model": None}
    excl_total = {}
    n_by_split = {}
    pred_rows = []
    inference_seconds = 0.0

    for split_name, p_s, p_e in eval_splits:
        acc[split_name] = defaultdict(_acc_empty)
        n_by_split[split_name] = int(((df["start_ts"] >= p_s) & (df["start_ts"] < p_e)).sum())
        stats = defaultdict(int)
        chunk = []
        chunk_size = int(ntc["eval_chunk_queries"])
        pred_model = chosen_holder["model"] if split_name == "test" else None
        t_inf = time.time()
        n_seen = 0
        stop = False
        gen = iter_user_queries(df, G, ntc, p_s, p_e, "eval", stats=stats)
        for q, cands, feats in gen:
            chunk.append((q, cands, feats))
            n_seen += 1
            if max_eval_queries is not None and n_seen >= max_eval_queries:
                stop = True
                break
            if len(chunk) >= chunk_size:
                _process_chunk(chunk, G, acc, split_name, models, ranker_model,
                               pred_model=pred_model,
                               pred_rows=pred_rows if pred_model else None)
                chunk = []
        if chunk:
            _process_chunk(chunk, G, acc, split_name, models, ranker_model,
                           pred_model=pred_model,
                           pred_rows=pred_rows if pred_model else None)
        inference_seconds += time.time() - t_inf
        excl_total[split_name] = dict(stats)
        if split_name == "val_select" and models:
            def _sel(m):
                d = acc["val_select"][m]["all"]
                return (d["hit5"], d["rr"])
            chosen_holder["model"] = max(models, key=_sel)
        if stop:
            break

    chosen_model = chosen_holder["model"]
    if chosen_model is None and models:
        chosen_model = models[0]

    metric_rows = []
    for split_name in acc:
        n_total = n_by_split.get(split_name, 0)
        for model in acc[split_name]:
            for sc, d in acc[split_name][model].items():
                n = d["n"]
                if n == 0:
                    continue
                for met, val in (("hit@1", d["hit1"] / n), ("hit@3", d["hit3"] / n),
                                 ("hit@5", d["hit5"] / n), ("mrr@5", d["rr"] / n)):
                    metric_rows.append(dict(task="next_tower", split=split_name, scenario=sc,
                                            model=model, metric=met, value=round(val, 6),
                                            n_evaluable=n, n_total=n_total, seed=seed,
                                            train_seconds=round(train_seconds, 2),
                                            inference_seconds=round(inference_seconds, 2)))
        ct = acc[split_name].get("current_tower")
        if ct:
            for sc, d in ct.items():
                if d["n"]:
                    metric_rows.append(dict(task="next_tower", split=split_name, scenario=sc,
                                            model="candidate_generator", metric="candidate_recall",
                                            value=round(d["in_cand"] / d["n"], 6),
                                            n_evaluable=d["n"], n_total=n_total, seed=seed,
                                            train_seconds=round(train_seconds, 2),
                                            inference_seconds=round(inference_seconds, 2)))

    pred_path = None
    if pred_rows:
        pred_df = pd.DataFrame(pred_rows, columns=PRED_COLS)
        pred_df["prediction_ts"] = pd.to_datetime(pred_df["prediction_ts"])
        pred_path = os.path.join(out_dir, "next_tower_predictions.parquet")
        pred_df.to_parquet(pred_path, index=False)

    metrics_path = os.path.join(out_dir, "next_tower_metrics.csv")
    pd.DataFrame(metric_rows, columns=METRIC_COLS).sort_values(
        ["split", "model", "scenario", "metric"]).to_csv(metrics_path, index=False)
    # Не перезаписываем results_duration/metrics.csv (защищён SHA-256 манифестом части 1)
    norm_metrics = os.path.normpath(metrics_csv).replace("\\", "/") if metrics_csv else ""
    if norm_metrics.endswith("results_duration/metrics.csv"):
        metrics_csv = "metrics.csv"
    n_after = upsert_metrics(metrics_csv, metric_rows) if metric_rows and metrics_csv else 0

    manifest = {
        "module": "next_tower",
        "created_at": pd.Timestamp.now().isoformat(),
        "sessions_path": sessions_path,
        "n_sessions": int(len(df)),
        "split": {k: str(v) for k, v in split.items()},
        "val_select_start": str(val_select_start),
        "seed": seed,
        "config_next_tower": ntc,
        "catboost_available": bool(_HAVE_CATBOOST),
        "scipy_available": bool(_HAVE_SCIPY),
        "ranker_trained": ranker_model is not None,
        "train_include_target": ntc["train_include_target"],
        "train_rows": train_stats.get("train_rows", 0),
        "train_globals_policy": "expanding_7d_strict_before_block",
        "train_groups": train_stats.get("train_groups", 0),
        "train_seconds": round(train_seconds, 2),
        "inference_seconds": round(inference_seconds, 2),
        "total_seconds": round(time.time() - t_start, 2),
        "n_by_split": n_by_split,
        "exclusions": excl_total,
        "train_stats": train_stats,
        "models_evaluated": models,
        "chosen_model": chosen_model,
        "metrics_csv_rows_total": n_after,
        "model_metadata": ranker_meta,
        "ranker_model_path": os.path.join(out_dir, ranker_meta["model_file"]) if ranker_meta else None,
        "feature_importance_path": os.path.join(out_dir, "feature_importance.csv") if ranker_meta else None,
        "feature_importance_top10": ranker_meta["top_features"] if ranker_meta else [],
        "artifacts": [p for p in [pred_path, metrics_path] if p]
        + ([os.path.join(out_dir, "catboost_ranker.cbm"), os.path.join(out_dir, "feature_importance.csv"), os.path.join(out_dir, "model_metadata.json")] if ranker_meta else []),
    }
    with open(os.path.join(out_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)
    return manifest


def upsert_metrics(csv_path, new_rows):
    """Атомарный upsert в общий metrics.csv (тот же протокол, что в части 1)."""
    new = pd.DataFrame(new_rows, columns=METRIC_COLS)
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        keys = new[["task", "split", "scenario", "model", "metric"]].drop_duplicates()
        old = old.merge(keys, on=["task", "split", "scenario", "model", "metric"],
                        how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns=["_merge"])
    else:
        old = pd.DataFrame(columns=METRIC_COLS)
    out = pd.concat([old, new], ignore_index=True) if len(old) else new.copy()
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    tmp = csv_path + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, csv_path)
    return len(out)


def verify_next_tower_artifacts(out_dir):
    issues = []
    pred_path = os.path.join(out_dir, "next_tower_predictions.parquet")
    if not os.path.exists(pred_path):
        issues.append("missing: next_tower_predictions.parquet")
        return issues
    p = pd.read_parquet(pred_path)
    missing = set(PRED_COLS) - set(p.columns)
    if missing:
        issues.append("missing columns: %s" % sorted(missing))
        return issues
    if "rank" in p.columns:
        bad = p.groupby("session_id")["rank"].apply(
            lambda s: sorted(s.tolist()) != list(range(1, len(s) + 1)))
        if bad.any():
            issues.append("non-contiguous ranks for %d sessions" % int(bad.sum()))
    if p[PRED_COLS].isna().any().any():
        issues.append("NaN values in predictions")
    manifest_path = os.path.join(out_dir, "run_manifest.json")
    if not os.path.exists(manifest_path):
        issues.append("missing: run_manifest.json")
        return issues
    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    model_file = (man.get("model_metadata") or {}).get("model_file")
    if model_file and not os.path.isfile(os.path.join(out_dir, model_file)):
        issues.append(f"missing: {model_file}")
    if "prediction_ts" in p.columns and len(p):
        ts = pd.to_datetime(p["prediction_ts"])
        split = {**SPLIT_DEFAULTS, **man.get("split", {})}
        if ts.min() < pd.Timestamp(split["val_end"]) or ts.max() >= pd.Timestamp(split["test_end"]):
            issues.append("predictions outside test period")
    return issues


def main(argv=None):
    ap = argparse.ArgumentParser(description="Участник 2: прогноз следующей точки подключения")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--sessions", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--sample-users", type=int, default=None)
    ap.add_argument("--skip-ranker", action="store_true")
    ap.add_argument("--max-eval-queries", type=int, default=None)
    ap.add_argument("--save-model-only", action="store_true")
    args = ap.parse_args(argv)
    run(config_path=args.config, sessions_path=args.sessions, out_dir=args.out_dir,
        sample_users=args.sample_users, skip_ranker=args.skip_ranker,
        max_eval_queries=args.max_eval_queries, save_model_only=args.save_model_only)


if __name__ == "__main__":
    main()
