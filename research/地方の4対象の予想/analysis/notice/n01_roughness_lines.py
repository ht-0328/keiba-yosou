"""荒れやすさの区切りを対象ごとに決め、「選ぶ」の期間で名前と結果の向きが合うかを確かめる。

「作る」の期間の、発走 14 分前の単勝の売れ方から見た「4番人気以下が勝つ見込み」を3等分する。最後の評価の期間は読まない。
出力: data/notice-roughness.json（対象 → 区切り2つ）と notice/荒れやすさの確かめ.md。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

for folder in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import common  # noqa: E402
import odds  # noqa: E402
import roughness  # noqa: E402

OUT = base.REPORTS / "notice"


def chances(target: str, period: str) -> pd.DataFrame:
    """レースごとの見込みと、実際に4番人気以下（買う時刻の人気）が勝ったか。勝ち馬がいないレースは除く。"""
    horses = odds.live(target, period, base.MAIN_MINUTES)[0]
    horses["share"] = 1 / horses["win"]
    horses["rank"] = horses.groupby("race_id")["win"].rank(method="first")
    seen = horses.groupby("race_id")[["rank", "share"]].apply(lambda race: roughness.outsider_chance(race["rank"], race["share"])).rename("chance")
    won = odds.entries(target, period).query("finish == 1")[["race_id", "horse_no"]].merge(horses, on=["race_id", "horse_no"])
    return seen.to_frame().join(won.groupby("race_id")["rank"].min().ge(roughness.FROM_RANK).rename("outsider"), how="inner").reset_index()


def main() -> None:
    lines, rows = {}, []
    for target in base.TARGETS:
        built = chances(target, "作る")
        lines[target] = [round(float(built["chance"].quantile(at)), 3) for at in (1 / 3, 2 / 3)]
        for period, table in (("作る", built), ("選ぶ", chances(target, "選ぶ"))):
            table["name"] = [roughness.judge(chance, tuple(lines[target])).name for chance in table["chance"]]
            for name in roughness.NAMES:
                part = table[table["name"] == name]
                rows.append([target, period, name, len(part), common.pct(part["chance"].mean()), common.pct(part["outsider"].mean())])
    (base.DATA / "notice-roughness.json").write_text(json.dumps(lines, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    OUT.mkdir(parents=True, exist_ok=True)
    body = common.table(["対象", "期間", "荒れやすさ", "レース", "4番人気以下が勝つ見込み（平均）", "実際に勝った割合"], rows)
    (OUT / "荒れやすさの確かめ.md").write_text(f"# 荒れやすさの確かめ\n\n区切りは「作る」の3等分点。買う時刻は発走 14 分前。\n\n{body}\n", encoding="utf-8", newline="\n")
    print(lines, body, sep="\n")


if __name__ == "__main__":
    main()
