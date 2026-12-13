"""人気馬の「普段より危ない」の判定（既存モデルの修正計画の 1「人気馬の4着以下」）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..danger import DANGER, FLAGGED_SHARES, IS_DANGER, DangerJudge, DangerThreshold


def test_danger_threshold_prefers_a_line_that_separates_the_losers():
    rng = np.random.default_rng(0)
    danger = pd.Series(rng.uniform(-0.1, 0.2, 2000))
    # 危険度が 0.08 以上の馬だけ、実際に負けやすい
    lost = pd.Series((rng.uniform(size=2000) < np.where(danger >= 0.08, 0.75, 0.40)).astype(int))
    assert DangerThreshold().choose(danger, lost) == 0.08


def test_danger_threshold_measures_losses_beyond_the_market():
    rng = np.random.default_rng(1)
    n = 4000
    # 2〜3番人気のように、人気帯の中でオッズから見た4着以下の確率に幅がある。危険度の高い馬ほど市場からは強いと見られているが、
    # 実際の4着以下率はどの馬も 0.53 で同じ（危険度 0.05 以上の馬は、市場の見立てより大きく負ける）
    danger = pd.Series(rng.uniform(0.0, 0.1, n))
    market = pd.Series(np.where(danger >= 0.05, 0.43, 0.56))
    lost = pd.Series((rng.uniform(size=n) < 0.53).astype(int))
    assert DangerThreshold().choose(danger, lost, market) == 0.05
    # 前の物差し（4着以下率そのもの）では差が出ず、線が決まる根拠が無い
    assert DangerThreshold().choose(danger, lost) != 0.05


def test_danger_threshold_for_the_first_favorite_flags_the_top_share_of_the_validation_data():
    rng = np.random.default_rng(1)
    danger = pd.Series(rng.uniform(0.0, 0.1, 4000))
    line = DangerThreshold().choose_for("1番人気", danger)
    # 検証データの危険度の高いほうから 5% が線以上になる
    assert FLAGGED_SHARES["1番人気"] == 0.05
    assert line == danger.quantile(0.95)
    assert (danger >= line).mean() == 0.05


def test_danger_threshold_draws_no_line_for_the_other_bands():
    danger = pd.Series(np.random.default_rng(1).uniform(0.0, 0.1, 4000))
    chooser = DangerThreshold()
    assert np.isnan(chooser.choose_for("2〜3番人気", danger))
    assert np.isnan(chooser.choose_for("4〜5番人気", danger))


def test_danger_threshold_for_a_band_needs_enough_flagged_horses():
    # 上位 5% が 30頭に満たない検証データ（600頭未満）では、線を置かない
    assert np.isnan(DangerThreshold().choose_for("1番人気", pd.Series(np.linspace(0.0, 0.1, 599))))
    assert not np.isnan(DangerThreshold().choose_for("1番人気", pd.Series(np.linspace(0.0, 0.1, 600))))


def test_danger_threshold_needs_enough_flagged_horses():
    assert np.isnan(DangerThreshold().choose(pd.Series([-0.5] * 50), pd.Series([1] * 50)))


def test_danger_judge_uses_the_line_of_each_band():
    judged = DangerJudge({"1番人気": 0.05, "2〜3番人気": 0.1}).judge(
        pd.Series([0.40, 0.55, 0.70]), pd.Series([0.33, 0.50, 0.55]), pd.Series(["1番人気", "2〜3番人気", "4〜5番人気"]),
    )
    np.testing.assert_allclose(judged[DANGER], [0.07, 0.05, 0.15])
    # 4〜5番人気は線が無いので、危険度が高くても危険にしない
    assert judged[IS_DANGER].tolist() == ["危険", "", ""]
