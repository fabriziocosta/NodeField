"""Adapt the screening budget using only measured predictive performance."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


class ScreeningController:
    """Back off when a learned surrogate fails to rank newly scored graphs.

    Prequential correlations compare predictions made before a query with
    the returned costs. Periodically retry after a cooldown, because the
    surrogate may become useful after more genuine observations arrive.
    """

    def __init__(self, config):
        self.config = config
        self.reliability = None
        self.failures = 0
        self.cooldown_until = 0

    def factor(self, round_no, archive):
        if not self.config.adaptive_screening:
            return self.config.screen_factor
        if round_no <= self.cooldown_until:
            return 1
        if len(archive) > 1 and all(r.cost == archive[0].cost for r in archive):
            # A flat observed objective supplies no ranking signal yet.
            return 1
        return self.config.screen_factor

    def observe(self, round_no, predicted, actual):
        if predicted is None or len(predicted) < 4:
            return None
        p, y = rankdata(predicted), rankdata(actual)
        if p.std() < 1e-12 or y.std() < 1e-12:
            correlation = 0.0
        else:
            correlation = float(np.corrcoef(p, y)[0, 1])
        self.reliability = (
            correlation
            if self.reliability is None
            else 0.65 * self.reliability + 0.35 * correlation
        )
        if self.config.adaptive_screening:
            self.failures = self.failures + 1 if correlation < 0.1 else max(0, self.failures - 1)
            if self.failures >= 2 and self.reliability < 0.15:
                self.cooldown_until = round_no + 3
                self.failures = 0
        return correlation
