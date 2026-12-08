"""Fig 2 red-marker significance: six selectable methods over one panel's patient x week matrix.

Pure NumPy/SciPy. The corner FDA P lives in paper_viz and never passes through here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from typing import Any, Dict, List, NamedTuple, Tuple

import numpy as np
from scipy import stats as sp_stats

FIG2_TEST_MIN_N = 3
FIG2_TEST_MAX_ASSIGNMENTS = 60000
FIG2_DEFAULT_METHOD = "weekly_rank_sum"
_ALPHA = 0.05
_CLUSTER_THRESHOLD = 2.0
_TIE_RTOL = 1e-12
# Equals paper_viz.FIG2_BIN_DAYS; importing it would be circular. A test pins the equality.
_BIN_DAYS = 7


class Statistic(str, Enum):
    WELCH_T = "welch_t"
    RANK_SUM_Z = "rank_sum_z"


class Procedure(str, Enum):
    WEEKLY_THEORETICAL = "weekly_theoretical"
    WEEKLY_PERMUTATION = "weekly_permutation"
    CLUSTER_PERMUTATION = "cluster_permutation"

    @property
    def scope(self) -> str:
        return "cluster" if self is Procedure.CLUSTER_PERMUTATION else "weekly"

    @property
    def correction(self) -> str:
        return "within_panel_max_cluster" if self is Procedure.CLUSTER_PERMUTATION else "none"


@dataclass(frozen=True)
class MethodSpec:
    id: str
    label: str
    statistic: Statistic
    procedure: Procedure

    def metadata(self) -> Dict[str, Any]:
        """Top-level Fig 2 payload fields describing the red markers."""
        return {
            "test_method": self.id,
            "test_method_label": self.label,
            "test_statistic": self.statistic.value,
            "test_scope": self.procedure.scope,
            "correction": self.procedure.correction,
            "test_min_n_per_group": FIG2_TEST_MIN_N,
        }


FIG2_METHODS: Tuple[MethodSpec, ...] = (
    MethodSpec("weekly_welch", "Weekly Welch — uncorrected",
               Statistic.WELCH_T, Procedure.WEEKLY_THEORETICAL),
    MethodSpec("weekly_rank_sum", "Weekly rank-sum — uncorrected",
               Statistic.RANK_SUM_Z, Procedure.WEEKLY_THEORETICAL),
    MethodSpec("permutation_rank_sum", "Weekly permutation: rank-sum — uncorrected",
               Statistic.RANK_SUM_Z, Procedure.WEEKLY_PERMUTATION),
    MethodSpec("permutation_welch", "Weekly permutation: Welch — uncorrected",
               Statistic.WELCH_T, Procedure.WEEKLY_PERMUTATION),
    MethodSpec("cluster_rank_sum", "Cluster permutation: rank-sum — corrected within panel",
               Statistic.RANK_SUM_Z, Procedure.CLUSTER_PERMUTATION),
    MethodSpec("cluster_welch", "Cluster permutation: Welch — corrected within panel",
               Statistic.WELCH_T, Procedure.CLUSTER_PERMUTATION),
)
_METHOD_BY_ID: Dict[str, MethodSpec] = {m.id: m for m in FIG2_METHODS}


def parse_fig2_method(raw: str) -> MethodSpec:
    spec = _METHOD_BY_ID.get(raw)
    if spec is None:
        raise ValueError(
            "Fig 2 method must be one of " + ", ".join(m.id for m in FIG2_METHODS)
        )
    return spec


class _Batch(NamedTuple):
    stat: np.ndarray        # (A, W) signed, Responders minus Non Responders; NaN below min N
    degenerate: np.ndarray  # (A, W) zero Welch SE or an all-tied rank week
    df: np.ndarray          # (A, W) Welch-Satterthwaite df; NaN for rank-sum and degenerate cells


class _Finding(NamedTuple):
    start_col: int
    stop_col: int
    p: float


def fig2_significance(
    values: np.ndarray,
    is_responder: np.ndarray,
    bin_starts: np.ndarray,
    baseline_ends: np.ndarray,
    spec: MethodSpec,
    *,
    panel: str,
) -> Dict[str, Any]:
    """Red markers for one Fig 2 panel under the selected method.

    values is (patients, weeks) with NaN for no value; bin_starts are the week columns' start
    days; baseline_ends is each row's first testable day. Cells in bins that start before the
    row's baseline end are excluded, then rows with no remaining value are dropped. Returns
    JSON-safe first_sig_day, first_sig_p, and ascending sig_days. Inputs are never modified.
    panel names the panel in the assignment-cap error.
    """
    values = np.asarray(values, dtype=float)
    is_responder = np.asarray(is_responder)
    bin_starts = np.asarray(bin_starts)
    baseline_ends = np.asarray(baseline_ends)
    if values.ndim != 2:
        raise ValueError("Fig 2 significance needs a 2-D patient x week matrix")
    n_rows, n_cols = values.shape
    if is_responder.shape != (n_rows,) or is_responder.dtype != bool:
        raise ValueError("Fig 2 significance needs one boolean label per row")
    if baseline_ends.shape != (n_rows,):
        raise ValueError("Fig 2 significance needs one baseline end per row")
    if bin_starts.shape != (n_cols,) or not np.issubdtype(bin_starts.dtype, np.integer):
        raise ValueError("Fig 2 significance needs one integer bin start per column")
    if np.any(np.diff(bin_starts) <= 0):
        raise ValueError("Fig 2 bin starts must be strictly increasing")

    x = np.where(bin_starts[None, :] < baseline_ends[:, None], np.nan, values)
    keep = np.isfinite(x).any(axis=1)
    x = x[keep]
    lab = is_responder[keep]
    n_responders = int(lab.sum())
    if min(n_responders, lab.size - n_responders) < FIG2_TEST_MIN_N:
        return _summarize(bin_starts, [])

    if spec.procedure is Procedure.WEEKLY_THEORETICAL:
        findings = _weekly_theoretical(x, lab, spec.statistic)
    elif spec.procedure is Procedure.WEEKLY_PERMUTATION:
        findings = _weekly_permutation(x, lab, spec, panel)
    elif spec.procedure is Procedure.CLUSTER_PERMUTATION:
        findings = _cluster_permutation(x, lab, bin_starts, spec, panel)
    else:
        raise AssertionError(f"unhandled Fig 2 procedure {spec.procedure}")
    return _summarize(bin_starts, findings)


def _assignments(n: int, k: int, spec: MethodSpec, panel: str) -> np.ndarray:
    """(C(n, k), n) bool label assignments in combinations order; includes the observed one."""
    count = math.comb(n, k)
    if count > FIG2_TEST_MAX_ASSIGNMENTS:
        raise ValueError(
            f"Fig 2 {panel}: {spec.id} needs {count} label assignments ({k} vs {n - k}), "
            f"above the cap of {FIG2_TEST_MAX_ASSIGNMENTS}. There is no sampling fallback."
        )
    out = np.zeros((count, n), dtype=bool)
    if k:
        idx = np.array(list(combinations(range(n), k)), dtype=np.intp)
        out[np.arange(count)[:, None], idx] = True
    return out


def _observed_row(assign: np.ndarray, lab: np.ndarray) -> int:
    return int(np.flatnonzero((assign == lab[None, :]).all(axis=1))[0])


def _statistic(statistic: Statistic, x: np.ndarray, assign: np.ndarray) -> _Batch:
    """Signed statistic for every assignment (A, P) over every week of x (P, W).

    Group counts are recomputed per assignment, so a week's eligibility can change with labels.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        if statistic is Statistic.WELCH_T:
            return _welch(x, assign)
        return _rank_sum(x, assign)


def _welch(x: np.ndarray, assign: np.ndarray) -> _Batch:
    finite = np.isfinite(x)
    # Centering each week keeps the one-pass sums of squares from cancelling.
    shift = np.where(finite, x, 0.0).sum(axis=0) / np.maximum(finite.sum(axis=0), 1)
    centered = np.where(finite, x - shift, 0.0)
    counts = finite.astype(float)
    hi, constant = _constant_groups(x, assign)
    groups = []
    for side, weights in enumerate((assign.astype(float), (~assign).astype(float))):
        n = weights @ counts
        total = weights @ centered
        mean = total / n
        ss = np.maximum(weights @ (centered * centered) - total * mean, 0.0)
        # A constant group can leave roundoff in ss; exact max == min keeps its variance at zero.
        var = np.where(constant[side], 0.0, ss / (n - 1))
        groups.append((n, mean, var, hi[side], constant[side]))
    (n_r, mean_r, var_r, hi_r, const_r), (n_n, mean_n, var_n, hi_n, const_n) = groups
    degenerate = const_r & const_n
    se_r, se_n = var_r / n_r, var_n / n_n
    t = (mean_r - mean_n) / np.sqrt(se_r + se_n)
    # Two constant groups: compare the constants themselves, since their means can differ in
    # the last bit when the group sizes differ.
    t = np.where(degenerate, np.where(hi_r == hi_n, 0.0, np.sign(hi_r - hi_n) * np.inf), t)
    df = (se_r + se_n) ** 2 / (se_r ** 2 / (n_r - 1) + se_n ** 2 / (n_n - 1))
    testable = (n_r >= FIG2_TEST_MIN_N) & (n_n >= FIG2_TEST_MIN_N)
    return _Batch(
        stat=np.where(testable, t, np.nan),
        degenerate=testable & degenerate,
        df=np.where(testable & ~degenerate, df, np.nan),
    )


def _constant_groups(x: np.ndarray, assign: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(2, A, W) group maximum and exact-constant flag, Responders first.

    Only a week with FIG2_TEST_MIN_N equal finite values can hold a testable constant group,
    so the (A, P, W) max/min runs on those weeks alone. Elsewhere the flag is False.
    """
    shape = (2, assign.shape[0], x.shape[1])
    hi = np.zeros(shape)
    constant = np.zeros(shape, dtype=bool)
    cols = [
        j for j in range(x.shape[1])
        if np.isfinite(x[:, j]).any()
        and np.unique(x[np.isfinite(x[:, j]), j], return_counts=True)[1].max() >= FIG2_TEST_MIN_N
    ]
    if not cols:
        return hi, constant
    sub = x[:, cols]
    finite = np.isfinite(sub)
    values = np.where(finite, sub, 0.0)[None, :, :]
    for side, member in enumerate((assign[:, :, None] & finite[None], ~assign[:, :, None] & finite[None])):
        top = np.where(member, values, -np.inf).max(axis=1)
        bottom = np.where(member, values, np.inf).min(axis=1)
        hi[side][:, cols] = top
        constant[side][:, cols] = top == bottom
    return hi, constant


def _rank_sum(x: np.ndarray, assign: np.ndarray) -> _Batch:
    finite = np.isfinite(x)
    ranks = np.nan_to_num(sp_stats.rankdata(x, axis=0, nan_policy="omit"))
    n_total = finite.sum(axis=0).astype(float)
    tie_term = np.zeros(x.shape[1])
    all_tied = np.zeros(x.shape[1], dtype=bool)
    for j in range(x.shape[1]):
        column = x[finite[:, j], j]
        if column.size:
            counts = np.unique(column, return_counts=True)[1].astype(float)
            tie_term[j] = float(np.sum(counts ** 3 - counts))
            all_tied[j] = column.max() == column.min()
    weights = assign.astype(float)
    n_r = weights @ finite.astype(float)
    n_n = n_total[None, :] - n_r
    u_r = weights @ ranks - n_r * (n_r + 1) / 2
    big_n = n_total[None, :]
    var = n_r * n_n / 12 * ((big_n + 1) - tie_term[None, :] / (big_n * (big_n - 1)))
    degenerate = np.broadcast_to(all_tied, n_r.shape)
    z = np.where(degenerate, 0.0, (u_r - n_r * n_n / 2) / np.sqrt(var))
    testable = (n_r >= FIG2_TEST_MIN_N) & (n_n >= FIG2_TEST_MIN_N)
    return _Batch(
        stat=np.where(testable, z, np.nan),
        degenerate=testable & degenerate,
        df=np.full(n_r.shape, np.nan),
    )


def _weekly_theoretical(x: np.ndarray, lab: np.ndarray, statistic: Statistic) -> List[_Finding]:
    batch = _statistic(statistic, x, lab[None, :])
    stat = batch.stat[0]
    findings = []
    for j in np.flatnonzero(~np.isnan(stat)):
        magnitude = abs(float(stat[j]))
        if math.isinf(magnitude):
            p = 0.0
        elif magnitude == 0.0:
            p = 1.0
        elif statistic is Statistic.WELCH_T:
            p = float(2 * sp_stats.t.sf(magnitude, batch.df[0, j]))
        else:
            p = float(2 * sp_stats.norm.sf(magnitude))
        if p < _ALPHA:
            findings.append(_Finding(int(j), int(j) + 1, p))
    return findings


def _weekly_permutation(x: np.ndarray, lab: np.ndarray, spec: MethodSpec, panel: str) -> List[_Finding]:
    findings = []
    assignments: Dict[Tuple[int, int], np.ndarray] = {}
    for j in range(x.shape[1]):
        rows = np.flatnonzero(np.isfinite(x[:, j]))
        week_lab = lab[rows]
        k = int(week_lab.sum())
        if k < FIG2_TEST_MIN_N or rows.size - k < FIG2_TEST_MIN_N:
            continue
        key = (int(rows.size), k)
        if key not in assignments:
            assignments[key] = _assignments(key[0], k, spec, panel)
        assign = assignments[key]
        null = np.abs(_statistic(spec.statistic, x[rows, j:j + 1], assign).stat[:, 0])
        observed = null[_observed_row(assign, week_lab)]
        if math.isinf(observed):
            hits = np.isinf(null)
        else:
            hits = null >= observed - _TIE_RTOL * max(1.0, observed)
        p = float(hits.sum() / null.size)
        if p < _ALPHA:
            findings.append(_Finding(j, j + 1, p))
    return findings


def _cluster_permutation(
    x: np.ndarray, lab: np.ndarray, bin_starts: np.ndarray, spec: MethodSpec, panel: str
) -> List[_Finding]:
    assign = _assignments(lab.size, int(lab.sum()), spec, panel)
    batch = _statistic(spec.statistic, x, assign)
    # Zero Welch SE and all-tied rank weeks are untestable here, so masses stay finite.
    stat = np.where(batch.degenerate, np.nan, batch.stat)
    joins = np.diff(bin_starts) == _BIN_DAYS
    running, start = _cluster_scan(stat, joins)
    null_mass = running.max(axis=1)
    obs = _observed_row(assign, lab)
    findings = []
    n_cols = running.shape[1]
    for j in range(n_cols):
        mass = running[obs, j]
        ends_here = j == n_cols - 1 or start[obs, j + 1] != start[obs, j]
        if mass <= 0 or not ends_here:
            continue
        p = float((null_mass >= mass - _TIE_RTOL * max(1.0, mass)).sum() / null_mass.size)
        if p < _ALPHA:
            findings.append(_Finding(int(start[obs, j]), j + 1, p))
    return findings


def _cluster_scan(stat: np.ndarray, joins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The one cluster rule, shared by the observed assignment and the null.

    stat (A, W), NaN = untestable. running[a, j] is the mass of the cluster ending at week j
    (0 where |stat| <= threshold), and start[a, j] is that cluster's first week. Both signs are
    scanned together, so running.max(axis=1) is the maximum mass over both signs.
    """
    n_assign, n_cols = stat.shape
    supra = np.abs(np.nan_to_num(stat)) > _CLUSTER_THRESHOLD
    sign = np.sign(np.nan_to_num(stat))
    magnitude = np.where(supra, np.abs(np.nan_to_num(stat)), 0.0)
    running = np.zeros((n_assign, n_cols))
    start = np.zeros((n_assign, n_cols), dtype=np.intp)
    running[:, 0] = magnitude[:, 0]
    for j in range(1, n_cols):
        cont = supra[:, j] & supra[:, j - 1] & joins[j - 1] & (sign[:, j] == sign[:, j - 1])
        running[:, j] = np.where(cont, running[:, j - 1], 0.0) + magnitude[:, j]
        start[:, j] = np.where(cont, start[:, j - 1], j)
    return running, start


def _summarize(bin_starts: np.ndarray, findings: List[_Finding]) -> Dict[str, Any]:
    if not findings:
        return {"first_sig_day": None, "first_sig_p": None, "sig_days": []}
    first = min(findings, key=lambda f: f.start_col)
    sig_days = sorted(
        int(day) for f in findings for day in bin_starts[f.start_col:f.stop_col]
    )
    return {
        "first_sig_day": int(bin_starts[first.start_col]),
        "first_sig_p": float(first.p),
        "sig_days": sig_days,
    }
