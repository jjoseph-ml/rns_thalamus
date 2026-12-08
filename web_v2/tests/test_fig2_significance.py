import json
import math
from itertools import combinations

import numpy as np
import pytest
from scipy import stats

from web_v2 import fig2_significance as sig_module
from web_v2.fig2_significance import (
    FIG2_DEFAULT_METHOD,
    FIG2_METHODS,
    FIG2_TEST_MAX_ASSIGNMENTS,
    FIG2_TEST_MIN_N,
    Procedure,
    fig2_significance,
    parse_fig2_method,
)
from web_v2.paper_viz import FIG2_BIN_DAYS

nan = np.nan
ALL_IDS = [m.id for m in FIG2_METHODS]
CLUSTER_IDS = ["cluster_rank_sum", "cluster_welch"]
EMPTY = {"first_sig_day": None, "first_sig_p": None, "sig_days": []}


def _run(values, is_responder, method_id, bin_starts=None, baseline_ends=None):
    values = np.asarray(values, dtype=float)
    if bin_starts is None:
        bin_starts = 91 + 7 * np.arange(values.shape[1])
    if baseline_ends is None:
        baseline_ends = np.full(values.shape[0], 90)
    return fig2_significance(
        values,
        np.asarray(is_responder, dtype=bool),
        np.asarray(bin_starts, dtype=np.int64),
        np.asarray(baseline_ends, dtype=np.int64),
        parse_fig2_method(method_id),
        panel="test panel",
    )


def _labels(n_responders, n_non_responders):
    return [True] * n_responders + [False] * n_non_responders


# Independent oracles: itertools enumeration plus SciPy, no module helpers.

def _welch_signed(r, n):
    if np.ptp(r) == 0 and np.ptp(n) == 0:
        return None
    return float(stats.ttest_ind(r, n, equal_var=False).statistic)


def _rank_signed(r, n):
    if np.ptp(np.concatenate([r, n])) == 0:
        return None
    res = stats.mannwhitneyu(r, n, method="asymptotic", use_continuity=False)
    return math.copysign(float(stats.norm.isf(res.pvalue / 2)), res.statistic - len(r) * len(n) / 2)


def _split(column, assign):
    finite = ~np.isnan(column)
    return column[finite & assign], column[finite & ~assign]


def _theoretical_p(statistic, r, n):
    if statistic == "welch_t":
        if np.ptp(r) == 0 and np.ptp(n) == 0:
            return 1.0 if r[0] == n[0] else 0.0
        return float(stats.ttest_ind(r, n, equal_var=False).pvalue)
    if np.ptp(np.concatenate([r, n])) == 0:
        return 1.0
    return float(
        stats.mannwhitneyu(r, n, method="asymptotic", use_continuity=False).pvalue
    )


def _permutation_abs(statistic, r, n):
    if statistic == "welch_t":
        t = stats.ttest_ind(r, n, equal_var=False).statistic
        return 0.0 if np.isnan(t) else abs(float(t))
    u = stats.mannwhitneyu(r, n, method="asymptotic", use_continuity=False).statistic
    return abs(float(u) - len(r) * len(n) / 2)


def _summary(bin_starts, findings):
    if not findings:
        return dict(EMPTY)
    first_cols, first_p = min(findings, key=lambda f: f[0][0])
    return {
        "first_sig_day": int(bin_starts[first_cols[0]]),
        "first_sig_p": first_p,
        "sig_days": sorted(int(bin_starts[c]) for cols, _p in findings for c in cols),
    }


def _weekly_oracle(statistic, procedure, values, lab, bin_starts):
    findings = []
    for j in range(values.shape[1]):
        column = values[:, j]
        r, n = _split(column, lab)
        if len(r) < 3 or len(n) < 3:
            continue
        if procedure == "theoretical":
            p = _theoretical_p(statistic, r, n)
        else:
            rows = np.flatnonzero(~np.isnan(column))
            observed = _permutation_abs(statistic, r, n)
            null = []
            for combo in combinations(range(len(rows)), len(r)):
                assign = np.zeros(len(rows), dtype=bool)
                assign[list(combo)] = True
                vals = column[rows]
                null.append(_permutation_abs(statistic, vals[assign], vals[~assign]))
            null = np.array(null)
            if np.isinf(observed):
                hits = np.isinf(null).sum()
            else:
                hits = (null >= observed - 1e-9 * max(1.0, observed)).sum()
            p = hits / len(null)
        if p < 0.05:
            findings.append(([j], p))
    return _summary(bin_starts, findings)


def _clusters(signed, bin_starts):
    out = []
    for j, s in enumerate(signed):
        if s is None or abs(s) <= 2.0:
            continue
        joins = (
            out
            and out[-1][0][-1] == j - 1
            and bin_starts[j] - bin_starts[j - 1] == 7
            and np.sign(signed[j - 1]) == np.sign(s)
        )
        if joins:
            out[-1][0].append(j)
            out[-1][1] += abs(s)
        else:
            out.append([[j], abs(s)])
    return out


def _cluster_oracle(statistic, values, lab, bin_starts):
    signed_fn = _welch_signed if statistic == "welch_t" else _rank_signed

    def scan(assign):
        signed = []
        for j in range(values.shape[1]):
            r, n = _split(values[:, j], assign)
            signed.append(None if len(r) < 3 or len(n) < 3 else signed_fn(r, n))
        return _clusters(signed, bin_starts)

    null = []
    for combo in combinations(range(len(lab)), int(lab.sum())):
        assign = np.zeros(len(lab), dtype=bool)
        assign[list(combo)] = True
        null.append(max((mass for _cols, mass in scan(assign)), default=0.0))
    null = np.array(null)
    findings = []
    for cols, mass in scan(lab):
        p = (null >= mass - 1e-9 * max(1.0, mass)).sum() / len(null)
        if p < 0.05:
            findings.append((cols, p))
    return _summary(bin_starts, findings)


def _oracle(method_id, values, lab, bin_starts):
    spec = parse_fig2_method(method_id)
    values = np.asarray(values, dtype=float)
    lab = np.asarray(lab, dtype=bool)
    statistic = spec.statistic.value
    if spec.procedure is Procedure.CLUSTER_PERMUTATION:
        return _cluster_oracle(statistic, values, lab, bin_starts)
    procedure = "theoretical" if spec.procedure is Procedure.WEEKLY_THEORETICAL else "permutation"
    return _weekly_oracle(statistic, procedure, values, lab, bin_starts)


def _assert_matches(actual, expected):
    assert actual["sig_days"] == expected["sig_days"]
    assert actual["first_sig_day"] == expected["first_sig_day"]
    if expected["first_sig_p"] is None:
        assert actual["first_sig_p"] is None
    else:
        assert actual["first_sig_p"] == pytest.approx(expected["first_sig_p"], rel=1e-9, abs=1e-15)


# Mixed 4 vs 4 panel: strong weeks, a 3 vs 3 week with missingness, an equal constant week,
# a calendar gap, a sign flip, a separated constant week, and a 2 vs 3 week.
MIXED = [
    [10, 9, 8, 5, 10, 0, 1, 3],
    [11, 12, 10, 5, 12, 1, 1, 7],
    [12, 11, nan, 5, 11, 2, 1, nan],
    [13, 14, 12, 5, 13, 3, 1, nan],
    [0, 1, 2, 5, 1, 10, 0, 4],
    [1, 0, nan, 5, 2, 11, 0, 6],
    [2, 3, 1, 5, 0, 12, 0, 5],
    [3, 2, 0, 5, 3, 13, 0, nan],
]
MIXED_LAB = _labels(4, 4)
MIXED_BINS = [91, 98, 105, 112, 126, 133, 140, 147]

# 5 vs 4 panel with ties, near ties, and weeks whose finite group sizes differ.
TIES = [
    [3, 2.5, 1, 0.1],
    [3, 3.1, 2, 0.2],
    [4, 4.7, 3, 0.3],
    [5, 5.2, nan, 0.4],
    [5, 6.0, nan, 0.5],
    [1, 1.1, 4, 0.15],
    [2, 2.9, 5, 0.25],
    [2, 0.4, 6, 0.35],
    [3, nan, 7, 0.45],
]
TIES_LAB = _labels(5, 4)
TIES_BINS = [91, 98, 105, 112]

# 6 vs 5 panel with a moderate, noisy shift and scattered missing cells.
NOISY = [
    [0.3, 2.8, 3.0, 1.1, 1.2, -0.3],
    [0.9, 1.3, 2.5, -0.2, 3.1, 0.1],
    [nan, 1.3, 1.4, 2.1, 2.3, 0.0],
    [0.1, 2.1, 0.9, 0.1, 1.9, -0.5],
    [-1.6, 0.6, 1.3, 0.4, 0.0, 0.2],
    [1.2, 1.2, 1.1, 2.0, 2.2, -0.1],
    [0.5, 1.0, -0.2, -0.8, 0.3, 0.2],
    [1.1, -1.3, -0.7, nan, -1.7, 0.1],
    [0.5, -0.7, 1.4, 0.8, 0.6, 0.4],
    [1.0, -1.3, 0.6, 0.6, -1.8, nan],
    [-0.3, 0.8, -0.4, 0.0, 0.3, -0.9],
]
NOISY_LAB = _labels(6, 5)
NOISY_BINS = [91, 98, 105, 112, 119, 126]

FIXTURES = {
    "mixed": (MIXED, MIXED_LAB, MIXED_BINS),
    "ties": (TIES, TIES_LAB, TIES_BINS),
    "noisy": (NOISY, NOISY_LAB, NOISY_BINS),
}


def test_method_table_matches_plan():
    assert [(m.id, m.label) for m in FIG2_METHODS] == [
        ("weekly_welch", "Weekly Welch — uncorrected"),
        ("weekly_rank_sum", "Weekly rank-sum — uncorrected"),
        ("permutation_rank_sum", "Weekly permutation: rank-sum — uncorrected"),
        ("permutation_welch", "Weekly permutation: Welch — uncorrected"),
        ("cluster_rank_sum", "Cluster permutation: rank-sum — corrected within panel"),
        ("cluster_welch", "Cluster permutation: Welch — corrected within panel"),
    ]
    assert FIG2_DEFAULT_METHOD == "weekly_rank_sum"
    assert FIG2_TEST_MIN_N == 3
    assert FIG2_TEST_MAX_ASSIGNMENTS == 60000
    assert sig_module._BIN_DAYS == FIG2_BIN_DAYS
    meta = {m.id: m.metadata() for m in FIG2_METHODS}
    assert meta["cluster_welch"] == {
        "test_method": "cluster_welch",
        "test_method_label": "Cluster permutation: Welch — corrected within panel",
        "test_statistic": "welch_t",
        "test_scope": "cluster",
        "correction": "within_panel_max_cluster",
        "test_min_n_per_group": 3,
    }
    assert meta["permutation_rank_sum"]["test_statistic"] == "rank_sum_z"
    assert {meta[i]["test_scope"] for i in ALL_IDS[:4]} == {"weekly"}
    assert {meta[i]["correction"] for i in ALL_IDS[:4]} == {"none"}
    assert {meta[i]["correction"] for i in CLUSTER_IDS} == {"within_panel_max_cluster"}


@pytest.mark.parametrize("method_id", ALL_IDS)
@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_matches_brute_force_oracle(fixture, method_id):
    values, lab, bins = FIXTURES[fixture]
    expected = _oracle(method_id, values, lab, np.array(bins))
    if fixture == "mixed":
        assert expected["sig_days"]
    _assert_matches(_run(values, lab, method_id, bin_starts=bins), expected)


def test_mixed_fixture_marks_by_method():
    bins = np.array(MIXED_BINS)
    welch = _run(MIXED, MIXED_LAB, "weekly_welch", bin_starts=bins)
    assert welch["sig_days"] == [91, 98, 105, 126, 133, 140]
    assert _run(MIXED, MIXED_LAB, "weekly_welch", bin_starts=bins)["first_sig_p"] == pytest.approx(
        stats.ttest_ind([10, 11, 12, 13], [0, 1, 2, 3], equal_var=False).pvalue
    )
    cluster_welch = _run(MIXED, MIXED_LAB, "cluster_welch", bin_starts=bins)
    assert 140 not in cluster_welch["sig_days"]
    cluster_rank = _run(MIXED, MIXED_LAB, "cluster_rank_sum", bin_starts=bins)
    assert 140 in cluster_rank["sig_days"]


def test_weekly_welch_zero_se_rules():
    lab = _labels(3, 3)
    separated = _run([[5], [5], [5], [0], [0], [0]], lab, "weekly_welch")
    assert separated == {"first_sig_day": 91, "first_sig_p": 0.0, "sig_days": [91]}
    assert stats.ttest_ind([5, 5, 5], [0, 0, 0], equal_var=False).pvalue == 0.0
    json.dumps(separated, allow_nan=False)
    assert _run([[5], [5], [5], [5], [5], [5]], lab, "weekly_welch") == EMPTY
    unequal = _run([[1.1]] * 3 + [[2.2]] * 3, lab, "weekly_welch")
    assert unequal["first_sig_p"] == 0.0


@pytest.mark.parametrize("method_id", ["weekly_welch", "permutation_welch"])
def test_equal_constant_groups_compare_values_not_means(method_id):
    lab = [False, False, True, True, True, False, False, True, False]
    assert _run([[7.652]] * 9, lab, method_id) == EMPTY


def test_weekly_rank_sum_ties_and_all_tied():
    lab = _labels(4, 4)
    tied = [[3], [3], [4], [5], [1], [2], [2], [3]]
    expected = stats.mannwhitneyu(
        [3, 3, 4, 5], [1, 2, 2, 3], method="asymptotic", use_continuity=False
    ).pvalue
    result = _run(tied, lab, "weekly_rank_sum")
    assert result["first_sig_p"] == pytest.approx(expected)
    assert _run([[2]] * 8, lab, "weekly_rank_sum") == EMPTY


def test_theoretical_and_exact_rank_sum_disagree_on_separated_3_vs_3():
    values = [[10], [11], [12], [0], [1], [2]]
    lab = _labels(3, 3)
    theoretical = _run(values, lab, "weekly_rank_sum")
    assert theoretical["sig_days"] == [91]
    assert theoretical["first_sig_p"] == pytest.approx(0.0495, abs=5e-5)
    flat = np.array(values, dtype=float)[:, 0]
    null = [
        _permutation_abs("rank_sum_z", flat[list(c)], np.delete(flat, list(c)))
        for c in combinations(range(6), 3)
    ]
    assert np.mean(np.array(null) >= 4.5) == pytest.approx(0.10)
    assert _run(values, lab, "permutation_rank_sum") == EMPTY


@pytest.mark.parametrize("method_id", ["permutation_rank_sum", "permutation_welch"])
def test_strong_single_week_exact_p_is_2_over_70(method_id):
    values = [[10.1], [11.3], [12.7], [13.9], [0.3], [1.1], [2.9], [3.7]]
    result = _run(values, _labels(4, 4), method_id, bin_starts=[98])
    assert result == {"first_sig_day": 98, "first_sig_p": pytest.approx(2 / 70), "sig_days": [98]}


@pytest.mark.parametrize("method_id", ["cluster_welch", "permutation_welch"])
def test_balanced_3_vs_3_exact_permutation_cannot_reject(method_id):
    values = [[10, 20], [11, 21], [12, 22], [0, 0], [1, 1], [2, 2]]
    assert _run(values, _labels(3, 3), method_id) == EMPTY


# Both groups hold 4.1, so swapping those rows is a tied assignment whose sums run in another order.
DUPLICATE = [[13.2], [9.5], [11.3], [11.4], [4.1], [1.9], [1.5], [2.8], [4.1]]


@pytest.mark.parametrize("method_id", ["permutation_welch", "cluster_welch"])
def test_roundoff_ties_count_inclusively(method_id):
    lab = _labels(5, 4)
    result = _run(DUPLICATE, lab, method_id)
    assert result["first_sig_p"] == pytest.approx(3 / 126)
    _assert_matches(result, _oracle(method_id, DUPLICATE, lab, np.array([91])))


def test_cluster_welch_roundoff_constant_week_is_untestable():
    values = np.column_stack([[10, 11, 12, 0, 1, 2, 3, 4, 5, 6], np.full(10, 0.1)])
    result = _run(values, _labels(3, 7), "cluster_welch")
    assert result == {"first_sig_day": 91, "first_sig_p": pytest.approx(1 / 120), "sig_days": [91]}


def test_weekly_permutation_zero_se_split_counts_infinite_ties():
    values = [[5], [5], [5], [5], [0], [0], [0], [0]]
    result = _run(values, _labels(4, 4), "permutation_welch")
    assert result["first_sig_p"] == pytest.approx(2 / 70)


SUSTAINED = [
    [10, 9, nan, 10, 11],
    [11, 12, nan, 12, 10],
    [12, 11, nan, 11, 13],
    [13, 14, nan, 13, 12],
    [0, 1, nan, 1, 2],
    [1, 0, nan, 2, 1],
    [2, 3, nan, 0, 3],
    [3, 2, nan, 3, 0],
]


def _sustained(middle):
    out = np.array(SUSTAINED, dtype=float)
    out[[0, 1, 2, 4, 5, 6], 2] = middle
    return out


@pytest.mark.parametrize(
    "method_id, middle, expected_days",
    [
        ("cluster_rank_sum", [10, 11, 12, 0, 1, 2], [91, 98, 112, 119]),
        ("cluster_rank_sum", [1, 1, 1, 0, 0, 0], [91, 98, 105, 112, 119]),
        ("cluster_welch", [1, 1, 1, 0, 0, 0], [91, 98, 112, 119]),
        ("cluster_welch", [10, 11, 12, 0, 1, 2], [91, 98, 105, 112, 119]),
    ],
)
def test_cluster_3_vs_3_middle_week(method_id, middle, expected_days):
    values = _sustained(middle)
    lab = np.array(_labels(4, 4))
    bins = np.array([91, 98, 105, 112, 119])
    result = _run(values, lab, method_id, bin_starts=bins)
    assert result["sig_days"] == expected_days
    _assert_matches(result, _oracle(method_id, values, lab, bins))


# A weak supra-threshold week only reaches significance when it joins the strong week.
WEAK_THEN_STRONG = [
    [1.5, 10],
    [2.8, 11],
    [2.1, 12],
    [1.9, 13],
    [-0.3, 0],
    [1.5, 1],
    [0.6, 2],
    [-0.2, 3],
]


@pytest.mark.parametrize("method_id", CLUSTER_IDS)
def test_cluster_calendar_gap_and_sign_break(method_id):
    lab = np.array(_labels(4, 4))
    values = np.array(WEAK_THEN_STRONG, dtype=float)
    joined = _run(values, lab, method_id, bin_starts=[91, 98])
    gap = _run(values, lab, method_id, bin_starts=[91, 105])
    assert joined["sig_days"] == [91, 98]
    assert gap["sig_days"] == [105]
    flipped = values.copy()
    flipped[:, 0] = -flipped[:, 0]
    assert _run(flipped, lab, method_id, bin_starts=[91, 98])["sig_days"] == [98]
    for bins in ([91, 98], [91, 105]):
        _assert_matches(_run(values, lab, method_id, bin_starts=bins), _oracle(method_id, values, lab, np.array(bins)))


@pytest.mark.parametrize("method_id", ALL_IDS)
def test_identical_groups_with_spread_flag_nothing(method_id):
    week = [1, 2, 3, 4, 1, 2, 3, 4]
    values = np.array([week, week[::-1], week], dtype=float).T
    assert _run(values, _labels(4, 4), method_id) == EMPTY


@pytest.mark.parametrize("method_id", ["cluster_welch"])
def test_empty_and_untestable_inputs(method_id):
    spec = parse_fig2_method(method_id)
    empty = fig2_significance(
        np.empty((0, 0)),
        np.empty((0,), dtype=bool),
        np.empty((0,), dtype=np.int64),
        np.empty((0,), dtype=np.int64),
        spec,
        panel="empty",
    )
    assert empty == EMPTY
    assert _run(np.full((8, 2), nan), _labels(4, 4), method_id) == EMPTY
    two_vs_two = [[10, 10], [11, 11], [0, 0], [1, 1]]
    assert _run(two_vs_two, _labels(2, 2), method_id) == EMPTY


@pytest.mark.parametrize(
    "values, lab, bins, ends",
    [
        (np.zeros(4), [True, True, False, False], [91], [90] * 4),
        (np.zeros((4, 1)), [True, False, False], [91], [90] * 4),
        (np.zeros((4, 1)), [True, True, False, False], [91], [90] * 3),
        (np.zeros((4, 2)), [True, True, False, False], [91], [90] * 4),
        (np.zeros((4, 2)), [True, True, False, False], [98, 91], [90] * 4),
        (np.zeros((4, 2)), [True, True, False, False], [91, 91], [90] * 4),
    ],
)
def test_invalid_shapes_raise(values, lab, bins, ends):
    with pytest.raises(ValueError):
        fig2_significance(
            values,
            np.array(lab, dtype=bool),
            np.array(bins, dtype=np.int64),
            np.array(ends, dtype=np.int64),
            parse_fig2_method("cluster_welch"),
            panel="bad",
        )


@pytest.mark.parametrize("method_id", ["weekly_rank_sum"])
def test_late_baseline_matches_manual_mask(method_id):
    values = np.array(NOISY, dtype=float)
    bins = np.array(NOISY_BINS)
    ends = np.full(11, 90)
    ends[[1, 7]] = [113, 99]
    manual = values.copy()
    manual[1, bins < 113] = nan
    manual[7, bins < 99] = nan
    masked = _run(values, NOISY_LAB, method_id, bin_starts=bins, baseline_ends=ends)
    assert masked == _run(manual, NOISY_LAB, method_id, bin_starts=bins)


@pytest.mark.parametrize("method_id", ["weekly_welch"])
def test_straddling_bin_is_masked_and_next_bin_is_kept(method_id):
    week = [10.1, 11.3, 12.7, 13.9, 0.3, 1.1, 2.9, 3.7]
    values = np.array([week, week], dtype=float).T
    result = _run(values, _labels(4, 4), method_id, bin_starts=[84, 91], baseline_ends=[90] * 8)
    assert result["first_sig_day"] == 91
    assert 84 not in result["sig_days"]


@pytest.mark.parametrize("method_id", ["weekly_rank_sum"])
def test_masked_patient_does_not_block_others(method_id):
    week = [[10.1], [11.3], [12.7], [13.9], [-50.0], [0.3], [1.1], [2.9], [3.7]]
    lab = [True] * 4 + [False] * 5
    ends = [90, 90, 90, 90, 400, 90, 90, 90, 90]
    masked = _run(week, lab, method_id, bin_starts=[98], baseline_ends=ends)
    without = _run([row for i, row in enumerate(week) if i != 4], _labels(4, 4), method_id, bin_starts=[98])
    assert masked == without
    assert masked["sig_days"] == [98]


@pytest.mark.parametrize("method_id", CLUSTER_IDS)
def test_emptied_row_is_dropped_before_enumeration(method_id):
    values = [[10.1], [11.3], [12.7], [13.9], [99.0], [0.3], [1.1], [2.9], [3.7]]
    lab = [True] * 5 + [False] * 4
    ends = [90, 90, 90, 90, 800, 90, 90, 90, 90]
    result = _run(values, lab, method_id, bin_starts=[98], baseline_ends=ends)
    assert result["first_sig_p"] == pytest.approx(2 / 70)


def test_cap_counts_kept_rows_only():
    assert math.comb(20, 10) > FIG2_TEST_MAX_ASSIGNMENTS >= math.comb(18, 9)
    rng = np.random.default_rng(3)
    values = np.vstack([rng.normal(size=(9, 4)), [[nan] * 4], rng.normal(size=(9, 4)), [[nan] * 4]])
    lab = [True] * 10 + [False] * 10
    for method_id in CLUSTER_IDS:
        _run(values, lab, method_id)


@pytest.mark.parametrize("method_id", ["permutation_welch", "cluster_rank_sum"])
def test_ten_vs_nine_exceeds_cap(method_id):
    assert math.comb(19, 10) > FIG2_TEST_MAX_ASSIGNMENTS
    values = np.arange(19, dtype=float).reshape(19, 1)
    with pytest.raises(ValueError, match="92378") as excinfo:
        _run(values, _labels(10, 9), method_id)
    message = str(excinfo.value)
    assert "test panel" in message
    assert method_id in message
    assert "60000" in message


@pytest.mark.parametrize("method_id", ["permutation_rank_sum", "cluster_welch"])
def test_twelve_vs_seven_panel_is_enumerated(method_id):
    rng = np.random.default_rng(11)
    values = rng.normal(size=(19, 4))
    values[:12, 1:3] += 10.0
    result = _run(values, _labels(12, 7), method_id)
    assert result["sig_days"] == [98, 105]
    assert result["first_sig_p"] < 0.05


@pytest.mark.parametrize("method_id", ["weekly_rank_sum"])
def test_theoretical_methods_have_no_cap(method_id):
    assert math.comb(19, 10) > FIG2_TEST_MAX_ASSIGNMENTS
    values = np.arange(19, dtype=float).reshape(19, 1)
    assert _run(values, _labels(10, 9), method_id)["sig_days"] == [91]


@pytest.mark.parametrize("method_id", ["cluster_rank_sum"])
def test_repeatable_and_inputs_untouched(method_id):
    values = np.array(MIXED, dtype=float)
    before = values.copy()
    lab = np.array(MIXED_LAB)
    first = _run(values, lab, method_id, bin_starts=MIXED_BINS, baseline_ends=[100] * 8)
    second = _run(values, lab, method_id, bin_starts=MIXED_BINS, baseline_ends=[100] * 8)
    assert first == second
    np.testing.assert_array_equal(values, before)
    json.dumps(first, allow_nan=False)
    assert all(type(day) is int for day in first["sig_days"])
