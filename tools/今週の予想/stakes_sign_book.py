"""重賞ごとの型の一覧: どの重賞（特別競走番号）に、どの型（``StakesSignSet``）を使うか。"""

from __future__ import annotations

from 今週の予想.stakes_sign_set import StakesSignSet

#: 推定脚質のうち、前に行く馬。
_FRONT = ("逃げ", "先行")
#: 朝日杯フューチュリティステークス（過去10年の勝ち馬・3着以内に来た人気薄・4着以下に負けた人気馬を、別々に調べて作った型）。
_ASAHI_FS = StakesSignSet(
    name="朝日杯FS",
    win=(
        ("前走2着以内で前走1〜2番人気", lambda x: (x["prev_finish"] <= 2) & (x["prev_popularity"] <= 2)),
        ("前走の4角が2〜4番手", lambda x: x["prev_corner4"].between(2, 4)),
        ("1600m以上の経験あり", lambda x: x["long_runs_before"] >= 1),
        ("推定脚質が逃げ・先行", lambda x: x["style_before"].isin(_FRONT)),
        ("キャリア2〜3戦", lambda x: x["runs_before"].between(2, 3)),
    ),
    danger=(
        ("馬番が10番より外", lambda x: x["horse_no"] >= 10),
        ("前走が1400m以下", lambda x: x["prev_distance_m"] <= 1400),
        ("間隔が100日以上", lambda x: x["interval_days"] >= 100),
        ("前走で3番人気以下", lambda x: x["prev_popularity"] >= 3),
        ("馬体重460kg未満", lambda x: x["body_weight"] < 460),
    ),
    longshot=(
        ("前走を上がり1位で勝った", lambda x: (x["prev_finish"] == 1) & (x["prev_last3f_rank"] == 1)),
    ),
    fade=(
        ("前走3着以下", lambda x: x["prev_finish"] >= 3),
        ("7〜8枠", lambda x: x["frame_no"] >= 7),
    ),
)
#: 特別競走番号 → 型。
_BOOK: dict[str, StakesSignSet] = {"0012": _ASAHI_FS}


class StakesSignBook:
    """型を持っている重賞の一覧。型は重賞ごとに、過去の開催を調べて手で決める（勝ち馬・穴馬・危険な人気馬を別々に調べる）。

    型を足すときは、見つけた開催と別の開催（型を見ていない年）でも成り立つかを確かめてから足す。
    型の無い重賞は ``of`` が None を返し、重賞特化予想は前走の経路で補正した順位（``StakesForecast``）のままになる。

    例: 特別競走番号 ``0012``（朝日杯フューチュリティステークス）なら、朝日杯FS の型を返す。
    """

    def of(self, stakes_no: str | None) -> StakesSignSet | None:
        return _BOOK.get(str(stakes_no).strip()) if stakes_no is not None else None
