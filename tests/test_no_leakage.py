"""The leakage test asked for in the EDS revision (Task 2).

Synthetic cases pin down the gap-fill rule; the data-backed test runs the full
audit (checks a-e in aq/audit.py) over every target, budget and source set and
requires zero violations under the revised rule. It also records that the
submitted rule does violate the checks, so the fix is demonstrably necessary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aq import config as cfg
from aq.data import interpolate_short_gaps, station_series
from aq.features import build_design, build_sequences
from aq.splits import source_frames

HAS_DATA = cfg.DATA_FILE.exists()


@pytest.fixture
def issue_day(monkeypatch):
    monkeypatch.setattr(cfg, "FILL_RULE", "issue_day")


@pytest.fixture
def submitted(monkeypatch):
    monkeypatch.setattr(cfg, "FILL_RULE", "submitted")


def _station(values, start="2021-01-01", sheet="s"):
    dates = pd.date_range(start, periods=len(values), freq="D")
    raw = pd.Series(np.asarray(values, float), index=dates)
    return pd.DataFrame(dict(sheet=sheet, name=sheet, lat=0.0, lon=0.0, date=dates,
                             pm25=interpolate_short_gaps(raw).to_numpy(),
                             pm25_raw=raw.to_numpy()))


def _series_with_one_gap(gap_at=20, n=40):
    v = [10.0 + i for i in range(n)]
    v[gap_at] = np.nan
    return _station(v)


def test_issue_day_rule_drops_windows_whose_issue_day_or_target_is_filled(issue_day):
    daily = _series_with_one_gap(gap_at=20)
    dates = pd.DatetimeIndex(daily.date)
    design = build_design(station_series(daily, "s"))
    # window issued on the filled day 20 (target day 21) needs the fill's later bracket
    assert dates[21] not in design.index
    # window whose target is the filled day 20
    assert dates[20] not in design.index
    # a fill strictly inside the inputs is bracketed on or before the issue day: kept
    assert dates[25] in design.index and dates[19] in design.index
    # the sequence builder applies the same rule
    assert build_sequences(station_series(daily, "s")).index.equals(design.index)


def test_submitted_rule_kept_those_windows(submitted):
    daily = _series_with_one_gap(gap_at=20)
    dates = pd.DatetimeIndex(daily.date)
    design = build_design(station_series(daily, "s"))
    assert dates[21] in design.index and dates[20] in design.index


def test_sources_are_truncated_before_filling_so_a_gap_spanning_the_cutoff_stays_missing(issue_day):
    v = [10.0 + i for i in range(40)]
    v[20] = v[21] = np.nan                      # two-day interior gap
    daily = _station(v, sheet="station_8")
    dates = pd.DatetimeIndex(daily.date)
    frames = source_frames(daily, train_end=dates[20], target_first=dates[21],
                           sources=("station_8",))
    frame = frames["station_8"].set_index("date")
    assert np.isnan(frame.loc[dates[20], "pm25"])      # no later bracket available
    assert frame.loc[dates[19], "pm25"] == v[19]


def test_submitted_rule_filled_across_the_cutoff(submitted):
    v = [10.0 + i for i in range(40)]
    v[20] = v[21] = np.nan
    daily = _station(v, sheet="station_8")
    dates = pd.DatetimeIndex(daily.date)
    frame = source_frames(daily, train_end=dates[20], target_first=dates[21],
                          sources=("station_8",))["station_8"].set_index("date")
    assert not np.isnan(frame.loc[dates[20], "pm25"])   # the leak the revision removes


def test_build_design_refuses_frames_without_raw_values_under_the_fixed_rule(issue_day):
    daily = _series_with_one_gap()
    with pytest.raises(ValueError, match="pm25_raw"):
        build_design(daily[["date", "pm25"]])


@pytest.mark.skipif(not HAS_DATA, reason="station workbook not available; see data/README.md")
def test_pipeline_has_no_leakage_under_the_fixed_rule(issue_day):
    from aq.audit import audit_leakage

    summary, rows = audit_leakage(fill_rule="issue_day")
    assert summary["n_targets"] == 12
    bad = {k: v for k, v in summary["counts"].items() if v}
    assert not bad, f"leakage checks failed: {bad}\n{rows.head(20)}"


@pytest.mark.skipif(not HAS_DATA, reason="station workbook not available; see data/README.md")
def test_submitted_pipeline_violated_the_checks(submitted):
    """Documents why the fix was needed: the submitted rule fails a, b and c."""
    from aq.audit import audit_leakage

    summary, _ = audit_leakage(fill_rule="submitted")
    c = summary["counts"]
    assert c["a"] > 0 and c["b"] > 0 and c["c"] > 0
    assert c["d"] == 0 and c["e"] == 0
