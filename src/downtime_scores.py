"""Operational evaluation. Alert suppression never reads the future outcome."""

import numpy as np
from numba import njit
from sklearn.metrics import auc, average_precision_score, precision_recall_curve


def group_id(x):
    return (
        np.digitize(x.activity, [0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]) * 6
        + x.hour.astype(int).to_numpy() // 4
    )


def km_median(minutes, complete):
    """Median from product-limit survival, ignoring ties only after events."""
    if not len(minutes):
        return np.nan
    times, idx = np.unique(minutes, return_inverse=True)
    total = np.bincount(idx)
    observed = np.bincount(idx, weights=complete)
    at_risk = total[::-1].cumsum()[::-1]
    hits = np.flatnonzero(np.cumprod(1 - observed / at_risk) <= 0.5)
    return times[hits[0]] if len(hits) else np.nan


def time_baselines(x, d):
    group = group_id(x)
    r = d.remaining.to_numpy()
    done = d.complete.to_numpy()
    fallback = np.median(r[done])
    med = np.full(48, fallback)
    km = med.copy()
    for i in np.unique(group):
        sel = group == i
        if (sel & done).sum() >= 10:
            med[i] = np.median(r[sel & done])
            k = km_median(r[sel], done[sel])
            km[i] = k if np.isfinite(k) else med[i]
    return {"median": med, "KM": km}


def seasonal_key(d, weekday, scenario):
    origin = d.t.to_numpy() - int(scenario == "post15")
    return d.j.to_numpy() * 168 + weekday[origin] * 24 + origin // 4 % 24


def seasonal(d, weekday, scenario, m):
    keys = seasonal_key(d, weekday, scenario)
    label = d.label.to_numpy()
    ok = label >= 0
    keys = keys[ok]
    values = label[ok]
    cnt = np.bincount(keys, minlength=m * 168)
    pos = np.bincount(keys, weights=values, minlength=m * 168)
    global_slot = (pos.reshape(m, 168).sum(0) + 10 * values.mean()) / (
        cnt.reshape(m, 168).sum(0) + 10
    )
    return ((pos + 8 * np.tile(global_slot, m)) / (cnt + 8)).astype("f")


def probability_scores(y, p):
    prec, rec, _ = precision_recall_curve(y, p)
    return {
        "AP": average_precision_score(y, p),
        "PR_AUC": auc(rec, prec),
        "Brier": np.mean((p - y) ** 2),
        "prevalence": y.mean(),
        "positives": int(y.sum()),
    }


@njit(cache=True)
def suppress(j, t, p, allowed, threshold, cooldown):
    alerts = np.zeros(len(j), np.bool_)
    last_j = -1
    last_t = -10000
    for i in range(len(j)):
        if (
            allowed[i]
            and p[i] >= threshold
            and (last_j != j[i] or t[i] - last_t >= cooldown)
        ):
            alerts[i] = True
            last_j = j[i]
            last_t = t[i]
    return alerts


def gate(x, min_rate, night_rate):
    night = x.hour.to_numpy() < 6
    return (x.activity.to_numpy() >= min_rate) & (
        ~night | (x.usual_active.to_numpy() >= night_rate)
    )


def alarms(d, x, p, rule, cooldown):
    limit, rate, night = rule
    allowed = gate(x, rate, night)
    return suppress(d.j.to_numpy(), d.t.to_numpy(), p, allowed, limit, cooldown)


def select_rule(d, x, p, cfg, cooldown):
    total = len(np.unique(d.event.to_numpy()[d.label == 1]))
    if not total:
        raise ValueError("No positive validation events")
    valid = d.valid.to_numpy()
    positive = d.label.to_numpy() == 1
    j, t = d.j.to_numpy(), d.t.to_numpy()
    best = (-1.0, -np.inf)
    trials = []
    for rate in cfg["min_activity"]:
        for night in cfg["night_min_expected"]:
            allowed = gate(x, rate, night)
            for threshold in cfg["thresholds"]:
                alert = suppress(j, t, p, allowed, threshold, cooldown)
                tp = np.count_nonzero(alert & positive)
                pred = np.count_nonzero(alert & valid)
                f1 = 2 * tp / (total + pred)
                trials.append([threshold, rate, night, f1, pred, tp])
                if (f1, -pred) > best:
                    best = (f1, -pred)
                    choice = (threshold, rate, night)
    return choice, trials


def evaluate_policy(d, x, p, rule, ev, exposure, scenario, cooldown):
    valid = d.valid.to_numpy()
    pos = d.label.to_numpy() == 1
    alert = alarms(d, x, p, rule, cooldown)
    raw = (p >= rule[0]) & gate(x, *rule[1:])
    npos = pos.sum()
    events = np.unique(d.event.to_numpy()[pos])
    hits = d.event.to_numpy()[alert & pos]
    if len(hits) != len(np.unique(hits)):
        raise ValueError("Repeated true positive")
    count = int((valid & alert).sum())
    tp = len(hits)
    fp = count - tp
    raw_tp = int((raw & pos).sum())
    raw_count = int((raw & valid).sum())
    scores = {
        "precision": raw_tp / max(1, raw_count),
        "recall": raw_tp / max(1, npos),
        "F1": 2 * raw_tp / max(1, npos + raw_count),
        "event_precision": tp / max(1, count),
        "event_recall": tp / max(1, len(events)),
        "event_F1": 2 * tp / max(1, count + len(events)),
        "false_per_tower_day": fp / exposure,
        "alerts": count,
        "unscored_alerts": int((alert & ~valid).sum()),
        "true_events": tp,
        "eligible_events": len(events),
        "false_alerts": fp,
        "tower_days": exposure,
    }
    if scenario == "early":
        if tp:
            lead = (ev.s[hits] - d.t.to_numpy()[alert & pos]) * 15
            n_before = int((lead > 0).sum())
            scores.update(
                median_lead_min=float(np.median(lead)),
                share_before_start=float(n_before / tp),
                advance_recall=float(n_before / max(1, len(events))),
            )
        else:
            scores["advance_recall"] = 0.0
    return alert, scores
