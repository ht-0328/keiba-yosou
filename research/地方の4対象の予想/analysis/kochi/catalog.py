"""改善研究で比べた形の一覧。名前 → （まとまり, 形）。試した形は、良くないものも全部ここに入れて、k26_tried_forms.py が同じ物差しで数える。

まとまり:
- 1頭軸: 軸（1番人気・割安1位・2番人気・予想1位）× 相手の並べ方 × 頭数 × 券種
- 箱: 並べ方の上から n 頭（1番人気を足す・足さない）× 券種
- 軸2頭: 割安1位と1番人気を軸に、相手の並べ方 × 頭数 × 券種（決めた方式の形と、その点数を絞ったもの）
- 1頭・1組: 単勝・複勝、◎−○ だけの組
- 上位から: 全部の組から、期待値か確率の高い順に k 点（期待値の順は、9番人気までの馬だけで組むものも）
- 期待値順の組み合わせ: 期待値の高い順に買う形を、券種で組み合わせたもの（plans.VALUE_MIXES）
- 組み合わせ: 券種を組み合わせた1レースの買い方（plans.py）
"""

from __future__ import annotations

import here  # noqa: F401
import plans
import shapes
from tally import Form

FLOWS = ("ワイド", "馬連", "枠連", "3連複", "3連単・軸1着", "3連単・マルチ")
BOXES = ("ワイド", "馬連", "枠連", "馬単", "3連複", "3連単")
MAIN_ORDERS = ("割安順", "割安順（2〜12番人気）", "割安順（3〜9番人気）", "勝ちと3着内の割安順", "勝つ確率の差の順", "3着内率×複勝の下限の順", "来そうな順", "人気順")
Entry = tuple[str, Form]


def one_axis() -> dict[str, Entry]:
    out = {f"1番人気−{order}{count}頭・{ticket}": ("1頭軸", shapes.axis_form(ticket, "1番人気", order, count)) for order in MAIN_ORDERS for count in (2, 3, 4, 5) for ticket in FLOWS}
    out |= {f"1番人気−割高な順{count}頭・{ticket}": ("1頭軸", shapes.axis_form(ticket, "1番人気", "割高な順", count)) for count in (2, 3) for ticket in FLOWS}
    out |= {f"{axis}−{order}{count}頭・{ticket}": ("1頭軸", shapes.axis_form(ticket, axis, order, count)) for axis in ("割安1位", "2番人気", "予想1位") for order in ("割安順", "来そうな順") for count in (3, 4, 5) for ticket in FLOWS}
    return out


def boxes() -> dict[str, Entry]:
    out = {f"{order}{count}頭＋1番人気の箱・{ticket}": ("箱", shapes.box_form(ticket, order, count, True)) for order in (*MAIN_ORDERS, "割安順（1〜18番人気）", "割高な順") for count in (2, 3) for ticket in BOXES}
    out |= {f"割安順{count}頭＋1番人気の箱・{ticket}": ("箱", shapes.box_form(ticket, "割安順", count, True)) for count in (4, 5) for ticket in ("ワイド", "馬連", "枠連", "3連複")}
    return out | {f"{order}{count}頭の箱・{ticket}": ("箱", shapes.box_form(ticket, order, count, False)) for order in ("割安順", "来そうな順", "人気順") for count in (3, 4) for ticket in BOXES}


def two_axis() -> dict[str, Entry]:
    out = {f"◎○−{order}{count}頭・{ticket}": ("軸2頭", shapes.two_form(ticket, order, count)) for order in ("来そうな順", "割安順", "人気順") for count in (1, 2, 3, 4, 5, 6, 8) for ticket in ("3連複", "3連単")}
    whole = shapes.two_form("3連単", "来そうな順", 6)
    return out | {f"◎○−来そうな順6頭・3連単を{by}の順に{count}点": ("軸2頭", shapes.cut(whole, count, by)) for by in ("期待値", "確率") for count in (1, 2, 3, 4, 5, 6, 10, 15, 20)}


def singles() -> dict[str, Entry]:
    out = {f"{order}{count}頭・{ticket}": ("1頭・1組", shapes.single_form(ticket, order, count)) for order in ("割安順", "割安順（1〜18番人気）", "3着内率×複勝の下限の順", "来そうな順", "人気順") for count in (1, 2, 3) for ticket in ("単勝", "複勝")}
    out |= {f"◎−○・{ticket}": ("1頭・1組", shapes.pair_form(ticket)) for ticket in ("ワイド", "馬連", "枠連", "馬単")}
    return out | {"○→◎・馬単": ("1頭・1組", shapes.pair_form("馬単", back=True))}


def bests() -> dict[str, Entry]:
    counts = {"ワイド": (1, 2, 3, 5), "馬連": (1, 2, 3, 5), "枠連": (1, 2, 3, 5), "馬単": (1, 2, 3, 5), "3連複": (1, 2, 3, 5, 10, 15, 20), "3連単": (1, 2, 3, 5, 10, 15, 20, 30, 50)}
    out = {f"全部の組から{by}の順に{count}点・{ticket}": ("上位から", shapes.best_form(ticket, count, by)) for ticket, sizes in counts.items() for by in ("期待値", "確率") for count in sizes}
    return out | {f"9番人気までの組から期待値の順に{count}点・{ticket}": ("上位から", shapes.best_form(ticket, count, "期待値", last=9)) for ticket, sizes in counts.items() if ticket != "枠連" for count in sizes}


def everything() -> dict[str, Entry]:
    found = {**one_axis(), **boxes(), **two_axis(), **singles(), **bests()}
    found |= {name: ("期待値順の組み合わせ", form) for name, form in plans.value_mixes().items()}
    return found | {name: ("組み合わせ", form) for name, form in {**plans.PLANS, **plans.by_popularity()}.items()}
