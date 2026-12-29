#!/usr/bin/env python3
"""Run the paper-snapshot Oktoberfest with a terminating retention-time spline fit.

spectrum_fundamentals.metrics.percolator.get_aligned_predicted_retention_times retries a failing spline fit
forever (`except ValueError: continue` on unchanged data), which keeps one worker at 100% CPU without end for runs
whose anchor peptides cannot support the two-knot spline. This launcher leaves every successful fit untouched and,
only when the original fit raises ValueError, refits on de-duplicated anchors and then with a linear spline. A run
that still cannot be fitted raises RuntimeError instead of hanging. Each fallback is written to the log.
"""
from __future__ import annotations

import logging
import sys

import numpy as np
from scipy import interpolate

from spectrum_fundamentals.metrics import percolator as pc

logger = logging.getLogger('oktoberfest_patched')
_original = pc.spline


def _yfit(t, c, k, x):
    return interpolate.BSpline(t, c, k)(x)


def robust_spline(knots, x, y):
    try:
        return _original(knots, x, y)
    except ValueError as error:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        unique_x, inverse = np.unique(x, return_inverse=True)
        mean_y = np.bincount(inverse, weights=y) / np.bincount(inverse)
        print(f'SPLINE_FALLBACK {error} n={len(x)} unique={len(unique_x)}', file=sys.stderr, flush=True)
        try:
            t, c, k = interpolate.splrep(unique_x, mean_y, k=3, s=len(unique_x))
            return _yfit(t, c, k, x), t, c, k
        except (ValueError, TypeError):
            pass
        try:
            t, c, k = interpolate.splrep(unique_x, mean_y, k=1, s=len(unique_x))
            return _yfit(t, c, k, x), t, c, k
        except (ValueError, TypeError) as final:
            raise RuntimeError(f'retention-time alignment impossible: {final}') from final


pc.spline = robust_spline

if __name__ == '__main__':
    from oktoberfest.__main__ import main

    sys.exit(main())
