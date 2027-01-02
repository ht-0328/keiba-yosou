"""その日の、決める時刻に結果の届いているレースまでの合計を作る部品。"""

from __future__ import annotations

import pandas as pd

#: 使うのは、このレース番号だけ前のレースまで（2 = 2つ前まで）。買い目を決めるのは発走の 10 分前で、直前のレースの発走から 20〜25 分しかたっていない。
#: 通知の記録で数えると、高知では直前のレースの結果が1度も届いていなかった。届かない値を使うと、学習と過去の確かめだけが、本番より良い材料で数えることになる。
KNOWN_BEFORE = 2
RACE_NO = "race_no"


def totals_before(rows: pd.DataFrame, keys: list[str], columns: list[str]) -> pd.DataFrame:
    """``rows``（1行 = 同じ鍵・同じレース番号の合計）の行ごとの、同じ鍵の ``KNOWN_BEFORE`` つ前のレースまでの合計。そのレースが無ければ 0。

    レース番号で取り出すので、直前のレースの行が表に無くても（結果が届いていない）、有るときと同じ値になる。
    累計から後ろのレースの分を引く作り方はしない（小数の丸めの誤差に、後ろのレースの結果が残る）。
    """
    ordered = rows.sort_values(RACE_NO, kind="stable")
    totals = ordered[[*keys, RACE_NO]].join(ordered.groupby(keys)[columns].cumsum())
    wanted = ordered[keys].assign(**{RACE_NO: ordered[RACE_NO] - KNOWN_BEFORE})
    found = pd.merge_asof(wanted, totals, on=RACE_NO, by=keys)[columns].fillna(0.0)
    return found.set_axis(ordered.index).reindex(rows.index)
