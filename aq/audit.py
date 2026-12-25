"""Leakage audit of the forward-in-time protocol (revision Task 2).

For every forecast the pipeline evaluates or trains on, with issue day d, target
day d + 1, target station first report D0 and budget K, the audit checks:

  a. every input value was observed, or filled using only observations dated <= d;
  b. the target is an observed value, never a filled one;
  c. everything used to fit, standardize, validate, select or early-stop the
     source models for that target is dated <= D0 - 1, including the
     observations used to fill gaps;
  d. local baselines use only days D0 .. D0 + K - 1, and test days start at D0 + K;
  e. all methods in a comparison are scored on the identical set of
     (station, day) pairs.

It runs under either gap-fill rule (`cfg.FILL_RULE`), so the submitted pipeline
can be audited and the fixed one shown to pass. `tests/test_no_leakage.py`
asserts zero violations under the fixed rule.

Fill provenance comes straight from the raw series: a filled station-day is a
day inside an interior run of at most MAX_GAP missing days, and its fill uses the
observations that bracket that run (one before, one after). A fill therefore
"needs a later value" whenever its right bracket falls after the issue day.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from . import config as cfg
from .data import load_daily, nan_runs, station_metadata, station_series
from .evaluate import build_common_index
from .features import build_design, build_sequences
from .splits import select_targets, source_frames, train_end_for

ONE = timedelta(days=1)


def fill_provenance(daily: pd.DataFrame) -> dict[str, dict]:
    """{sheet: {filled day -> (left bracket, right bracket)}} from the raw series."""
    prov: dict[str, dict] = {}
    for sheet, sub in daily.groupby("sheet"):
        sub = sub.sort_values("date")
        raw = sub["pm25_raw"].to_numpy(dtype=float)
        dates = pd.DatetimeIndex(sub["date"])
        table = {}
        for start, stop, interior in nan_runs(np.isnan(raw)):
            if interior and (stop - start) <= cfg.MAX_GAP:
                left, right = dates[start - 1], dates[stop]
                for i in range(start, stop):
                    table[dates[i]] = (left, right)
        prov[sheet] = table
    return prov


def _window_checks(prov_s: dict, target_dates, cutoff=None):
    """Checks a/b (and c when `cutoff` is given) for windows whose target days are
    `target_dates`. A window issued on d spans inputs d-13 .. d."""
    a = b = c = 0
    rows = []
    for t in target_dates:
        d = t - ONE
        bad_a = None
        for k in range(cfg.SEQ_L):
            x = d - k * ONE
            if x in prov_s and prov_s[x][1] > d:      # fill bracketed after the issue day
                bad_a = (x, prov_s[x][1])
                break
        bad_b = t in prov_s                            # filled target
        bad_c = False
        if cutoff is not None:
            bad_c = t > cutoff
            for k in range(cfg.SEQ_L):
                x = d - k * ONE
                if x in prov_s and prov_s[x][1] > cutoff:  # fill needs post-cutoff data
                    bad_c = True
                    break
            if bad_b and prov_s[t][1] > cutoff:
                bad_c = True
        a += bad_a is not None
        b += bad_b
        c += bad_c
        if bad_a or bad_b or bad_c:
            rows.append(dict(target_day=t.date(), issue_day=d.date(),
                             a=bad_a is not None, b=bool(bad_b), c=bool(bad_c),
                             fill_day=(bad_a[0].date() if bad_a else None),
                             fill_right_bracket=(bad_a[1].date() if bad_a else None)))
    return dict(a=a, b=b, c=c, n=len(target_dates)), rows


def audit_leakage(daily: pd.DataFrame | None = None, fill_rule: str | None = None,
                  k_list=cfg.K_LIST):
    """Run checks a-e over every target, budget and source set.

    Returns (summary dict, DataFrame of violating windows). `c` is the brief's
    check (anything dated after D0 - 1 reaching the source models);
    `c_uniform` additionally counts source training windows that would fail
    checks a or b, i.e. the stricter rule the revised pipeline applies to
    training and evaluation alike.
    """
    if fill_rule is not None:
        cfg.FILL_RULE = fill_rule
    daily = load_daily() if daily is None else daily
    meta_frame = station_metadata(daily)
    meta = meta_frame.set_index("sheet")
    prov = fill_provenance(daily)
    targets = select_targets(daily, meta_frame)

    counts = {k: 0 for k in ("a", "b", "c", "c_uniform", "d", "e")}
    per_k = {int(K): dict(a=0, b=0, d=0, windows=0) for K in k_list}
    rows, n_train = [], 0

    for t in targets:
        d0 = meta.loc[t, "first"]
        cutoff = train_end_for(d0)
        frame = station_series(daily, t)
        design, seqs = build_design(frame), build_sequences(frame)
        if not design.index.equals(seqs.index):          # (e): shared validity rule
            counts["e"] += 1
            rows.append(dict(target=t, role="evaluation", check="e",
                             detail="tabular and sequence designs cover different days"))
        for K in k_list:
            test_start = d0 + K * ONE
            idx = build_common_index(design, not_before=test_start)
            if len(idx) == 0:
                continue
            per_k[int(K)]["windows"] += len(idx)
            cnt, bad = _window_checks(prov[t], idx)
            counts["a"] += cnt["a"]; counts["b"] += cnt["b"]
            per_k[int(K)]["a"] += cnt["a"]; per_k[int(K)]["b"] += cnt["b"]
            for r in bad:
                rows.append(dict(target=t, K=int(K), role="evaluation",
                                 check="a" if r["a"] else "b", **r))
            # (d) local baselines fit on target days D0 .. D0+K-1 only; tests start at D0+K
            adapt = design.index[(design.index >= d0) & (design.index < test_start)]
            d_bad = int(sum((tt - cfg.SEQ_L * ONE) < d0 for tt in adapt))
            d_bad += int((idx < test_start).sum())
            counts["d"] += d_bad; per_k[int(K)]["d"] += d_bad
        # (c) the source sets that feed ridge, the LSTM and gradient boosting for this target
        for s, sframe in source_frames(daily, cutoff, d0).items():
            sdes = build_design(sframe)
            n_train += len(sdes)
            cnt, bad = _window_checks(prov[s], sdes.index, cutoff=cutoff)
            counts["c"] += cnt["c"]
            counts["c_uniform"] += cnt["a"] + cnt["b"]
            for r in bad:
                if r["c"]:
                    rows.append(dict(target=t, source=s, role="source_training", check="c", **r))

    # the LSTM configuration-selection pool: sources before the earliest deployment
    earliest = meta.loc[targets, "first"].min()
    cut = train_end_for(earliest)
    for s, sframe in source_frames(daily, cut, earliest).items():
        sdes = build_design(sframe)
        cnt, bad = _window_checks(prov[s], sdes.index, cutoff=cut)
        counts["c"] += cnt["c"]
        counts["c_uniform"] += cnt["a"] + cnt["b"]
        for r in bad:
            if r["c"]:
                rows.append(dict(target="selection_pool", source=s, role="lstm_selection",
                                 check="c", **r))

    summary = dict(fill_rule=cfg.FILL_RULE, counts=counts, per_K=per_k,
                   n_targets=len(targets), n_source_training_windows=int(n_train),
                   n_filled_station_days=int(sum(len(p) for p in prov.values())))
    return summary, pd.DataFrame(rows)
