"""Transfer learning for next-day PM2.5 at newly deployed Abu Dhabi stations.

Several appealing results in this project were tested and refuted during
development; the guards in aq.evaluate and the tests exist so that they do not
get rebuilt by accident.

Typical use:

    from aq import config as cfg
    from aq.data import load_daily, station_metadata, wide_matrix
    from aq.features import build_design
    from aq.evaluate import build_common_index, score, Prediction

    daily = load_daily()
    meta = station_metadata(daily)

The one rule that matters: never derive an evaluation mask from a single
design's index. Call `aq.evaluate.build_common_index()` with every design that
takes part in the comparison, and score all of them on exactly that.
"""

from . import config, data, evaluate, features, models, splits, stages, stats

__version__ = "1.0.0"

__all__ = ["config", "data", "evaluate", "features", "models", "splits", "stages", "stats"]
