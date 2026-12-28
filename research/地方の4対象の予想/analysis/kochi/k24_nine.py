"""利用者の9項目に、数字で1つずつ答える表を作る（最後の評価を受けた方式のまま。どれも、もう見た期間）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k24_nine.py"

出力は kochi/改善-9項目.md。買う時刻は発走 14 分前。項目ごとに「人気順で同じことをしたら」を並べる。読み方と結論は 改善研究.md に書く。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import nine_axis  # noqa: E402
import nine_loss  # noqa: E402
import nine_tickets  # noqa: E402
import nine_upset  # noqa: E402
import plans  # noqa: E402
import tally  # noqa: E402
import year_swing  # noqa: E402

MINUTES = 14


def section(title: str, note: str, *tables: tuple[str, list[list[str]], list[str]]) -> list[str]:
    out = [f"## {title}", "", note, ""]
    for name, lines, head in tables:
        out += [f"### {name}", "", common.table(head, lines), ""]
    return out


def swing_table(table: list) -> tuple[list[list[str]], list[str]]:
    found = year_swing.table_of(table, {"決めた方式": plans.PLANS["決めた方式"], "人気順で同じ形": plans.by_popularity()["人気順で: 決めた方式の形（1・2番人気を軸に、3〜8番人気へ）"]}, (100, 148, 500))
    lines = [[row["買い方"], year_swing.WORLDS[row["正しいのは"]], f"{row['レース']}", f"{row['見込み']:.0%}", f"{row['下']:.0%}〜{row['上']:.0%}", f"{row['100%を割る割合']:.0%}", f"{row['80%以下の割合']:.0%}"] for _, row in found.iterrows()]
    return lines, ["買い方", "こうだとしたら", "続くレース", "見込みの回収率", "95%の幅", "100%を割る割合", "80%以下になる割合"]


def main() -> None:
    common.lower_priority()
    table = tally.load(MINUTES)
    done = nine_loss.decided_bets(MINUTES)
    races, horses, upset = nine_loss.by_race(done), nine_axis.horse_rows(table), nine_upset.race_rows(table)
    market = tally.run(table, plans.market_pair())
    grades = nine_upset.graded(upset)
    text = [f"# 高知ファイナルの重点改善: 9項目の答えの表（発走 {MINUTES} 分前）", "", "決めた方式（最後の評価を受けた方式）の中身を、作る（2020-01〜2024-06）・選ぶ（2024-07〜2026-03）・最後（2026-04〜12）に分けて数えた。どれも、もう見た期間。",
            "「市場の見込み」は、締め切りの3連単のオッズの割合から出した確率。「人気順で同じことをしたら」は、同じ組み方の馬を、人気の順だけで選んだもの。", ""]
    text += section("1. 高額配当に依存している原因", "1レースの回収率は、払戻の大きいレースの数で決まる。上位のレースの割合と、当たりの払戻の大きさを出す。",
                    ("決めた方式の払戻は、何レースに集まっているか", *nine_loss.dependence(races)), ("人気順で同じ形（1・2番人気を軸に、3〜8番人気へ）", *nine_loss.dependence(market)), ("3連単の当たりを、払戻の大きさで分ける", *nine_loss.payouts(done)),
                    ("運だけで、続く n レースの回収率がどれだけぶれるか（着順を2万回引き直した）", *swing_table(table)))
    text += section("2025-07〜2026-12（18か月）に負けた中身", "回収率 =（当たりの本数）×（1本の払戻）÷（買った額）。本数と払戻に分けて、買う時刻の予想の見込みと並べる。",
                    ("決めた方式の3連単", *nine_loss.breakdown(table, done)), ("人気順で同じことをしたら", *nine_loss.market_breakdown(table)), ("推奨度ごと（決めた方式）", *nine_loss.grades(races)))
    text += section("2. 本命馬の選定精度", "◎ = 2〜9番人気の中で、予想の勝つ確率 ÷ 単勝の売れ方 がいちばん大きい馬。○ = 1番人気。比べる相手は、2番人気と、2〜9番人気の全部の平均。", ("勝率・3着以内率と、市場の見込みとの比", nine_axis.main_table(horses), nine_axis.HORSE_HEAD))
    text += section("3. 穴馬の選定精度", "穴馬 = 買う時刻の単勝が10倍以上の馬。", ("選んだ穴馬の成績", nine_axis.longshot_table(horses), nine_axis.HORSE_HEAD), ("3着以内に来た穴馬のうち、選んだ馬に入っていた割合", *nine_axis.longshot_caught(table)))
    text += section("4. 軸馬が馬券圏外になった割合", "決めた方式の3連単24点は、軸2頭が両方とも3着以内（うち1頭は1着）でないと当たらない。", ("軸の置き方ごとの、圏外の割合", *nine_axis.axis_table(nine_axis.axis_rows(table))))
    text += section("5. 相手選びの精度", "軸2頭がそろって3着以内に来たレースで、残りの1頭を相手の上から何頭目までで拾えたか。", ("相手の並べ方ごと", *nine_axis.partner_table(table)))
    text += section("6. 購入点数", "1点 100 円で数えた。", ("点数を変えたときの回収率", nine_tickets.lines(table, nine_tickets.points_rows()), nine_tickets.HEAD))
    text += section("7. ワイド・馬連・枠連による安定", "1点 100 円で数えた。枠連は、買う時刻の実際の枠連のオッズがあるレース。", ("券種と組み方ごと", nine_tickets.lines(table, nine_tickets.steady_rows()), nine_tickets.HEAD))
    text += section("8. 3連複・3連単による収益", "1点 100 円で数えた。", ("組み方ごと", nine_tickets.lines(table, nine_tickets.profit_rows()), nine_tickets.HEAD))
    level = nine_upset.leveled(upset, "見込みの払戻")
    text += section("9. 堅い決着と荒れる決着の判別", "前もっての見込みと、実際の3連単の払戻の順位の相関（1 = 完全に当たる、0 = 分からない）:\n\n" + "\n".join(nine_upset.relation(upset)), ("前もって3つに分けたとき、実際の決着はどれだけ違ったか", *nine_upset.told(upset)),
                    ("堅め・ふつう・荒れ気味ごとの、買い方の回収率（作る／選ぶ／最後｜合計）", *nine_upset.split(table, level, nine_upset.LEVELS)), ("軸2頭がそろう見込み（推奨度の元）ごとの、買い方の回収率（作る／選ぶ／最後｜合計）", *nine_upset.split(table, grades, ("A（そろいやすい）", "B", "C（そろいにくい）"))),
                    ("軸2頭がそろう見込みごとの、軸の成績", *nine_upset.by_grade(upset)), ("推奨度 C のレースで1番人気を買わない形に替えたら（区切りと買う時刻を動かす）", *nine_upset.switched()))
    (here.OUT / "改善-9項目.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text[:60]))


if __name__ == "__main__":
    main()
