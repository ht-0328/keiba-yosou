"""RaceSheet から通知の文を作る。検査に通らない判断（買い目の無い交流重賞・高知ファイナルなど）は、文にせずに止める。

載せるもの: 競馬場・レース番号・レース名・発走時刻・レースの分類・推奨度・荒れやすさ・レースの型・単勝の狙い馬とその過去の成績（南関東と高知ファイナル）・◎ の単勝の過去の成績・印の馬（馬番・枠番・馬名・騎手・人気・オッズ・勝率・連対率・3着以内率）・
券種・買い目・点数・合計の金額・根拠・注意する人気馬・注目の穴馬。買い目は流しやフォーメーションの形にまとめる。
印は見立ての印（outlook_marks。◎ はレースの型で決め、○▲△△ は勝つ確率の順）で、買い目は決めた方式のまま。
注意する人気馬（決めた方式が買い目から外した人気馬）と注目の穴馬は、通知で別の印になった馬も載せる（RaceSheet.marked）。
買い目を見せるだけで、購入はしない。
"""

from __future__ import annotations

import base
import close_value
import decision
import top_single
from sheet import RaceSheet

from 今週の予想.bet_shapes import BetShapes

#: 推奨度が表しているもの。対象ごとの strategy.py の決め方に合わせる。
GRADE_MEANS = {base.GRADED: "当たりやすさ", base.KOCHI_FINAL: "当たりやすさ", base.BANEI: "当たりやすさ", base.SOUTH: "期待の利益"}
ORDERED = ("枠単", "馬単", "3連単")
#: 買い目の種類ごとの見出し。
KIND_NOTE = {decision.NORMAL: "", decision.FALLBACK: "（代わりの買い目。ふだんの条件を満たさないとき用）"}
#: 印の読み方の1行（印の馬の前に出す）。
MARK_NOTE = "○▲△△ は ◎ を除いた勝つ見込みの順。買い目は期待値と当たりやすさで別に選ぶ"
#: 単勝の狙い馬の決め方（通知に出す言い方。南関東の分。対象ごとの言い方は close_value.RULES が持つ）。
AIMED_MEANS = close_value.RULES[base.SOUTH].means
#: 狙い馬の買い目の行の見出しと、決めた方式の買い目との関係の断り。
AIMED_BETS = "狙い馬の買い目"
AIMED_BETS_NOTE = "上の買い目とは別に、単勝の狙い馬で買う分"
#: 型を決められないときの1行。
NO_TYPE = "レースの型: －（人気かオッズの無い馬がいるので決めない。◎ は勝つ見込み1位の馬）"
NO_CHANCE = "レースの型: －（勝つ見込みを作れなかったので決めない。印は買い目の印で、◎ は買う馬）"


class BadSheet(ValueError):
    """出してはいけない通知。理由は文に入れる。"""


def percent(value: float) -> str:
    return "－" if value != value else f"{value:.0%}"


def horse_line(mark: str, row) -> str:
    rank = "人気－" if row.rank != row.rank else f"{int(row.rank)}番人気"
    odds = "オッズ－" if row.odds != row.odds else f"{row.odds:.1f}倍"
    return (f"{mark} {int(row.horse_no)}番（{int(row.frame)}枠）{row.name} {row.jockey}｜{rank} {odds}｜"
            f"勝率 {percent(row.p_win)}・連対率 {percent(row.p_top2)}・3着以内率 {percent(row.p_top3)}")


def horse_lines(sheet: RaceSheet) -> list[str]:
    """印の付いた馬を、印の順に1頭1行。"""
    rows = {int(row.horse_no): row for row in sheet.horses.itertuples(index=False)}
    order = sorted(sheet.shown_marks.items(), key=lambda item: (decision.MARKS.index(item[1]), item[0]))
    return [horse_line(mark, rows[number]) for number, mark in order]


def combo(bet: tuple[str, int, int, int, int]) -> str:
    numbers = [str(number) for number in bet[1:4] if number]
    return ("→" if bet[0] in ORDERED else "-").join(numbers)


def bet_lines(sheet: RaceSheet) -> list[str]:
    """券種ごとに1行。例「- 3連単: フォーメーション 1着 2 → … 各 100円（8点）」。枠連・枠単は「枠番」と添える。"""
    bets = sheet.decision.bets
    out = []
    for ticket in dict.fromkeys(bet[0] for bet in bets):
        staked = [(combo(bet), bet[4]) for bet in bets if bet[0] == ticket]
        out.append(f"- {ticket}{'（枠番）' if ticket in base.FRAME_TICKETS else ''}: {BetShapes().staked_text(staked)}")
    return out


def bet_part(sheet: RaceSheet) -> list[str]:
    made = sheet.decision
    if made.kind == decision.SKIP:
        return ["買い目: 見送り", *(f"- 理由: {reason}" for reason in made.reasons), *aimed_bet_lines(sheet)]
    total = sum(bet[4] for bet in made.bets)
    kinds = "・".join(dict.fromkeys(bet[0] for bet in made.bets))
    return [f"買い目{KIND_NOTE[made.kind]}: {kinds}・{len(made.bets)}点・合計 {total:,}円", *bet_lines(sheet), *(f"- 根拠: {reason}" for reason in made.reasons), *aimed_bet_lines(sheet)]


def aimed_card_lines(sheet: RaceSheet) -> list[str]:
    """全頭の表の画像の買い目の欄に出す、狙い馬の買い目の行（券種ごとに1行。例「狙い馬の単勝: 6 100円」）。決めた方式の買い目の行（``bet_lines``）と同じ書き方にする。"""
    return [f"狙い馬の{ticket}: {number} {stake:,}円" for ticket, number, _, _, stake in aimed_bets(sheet)]


def type_lines(sheet: RaceSheet) -> list[str]:
    """レースの型と、印の読み方。例「レースの型: 固い（予想の勝つ見込み: 1位の馬 52%・4番人気以下の合計 18%）→ ◎ は能力どおり、いちばん勝ちそうな馬」。"""
    if sheet.horses["p_win"].isna().any():
        return [NO_CHANCE]
    found = sheet.race_kind
    if found is None:
        return [NO_TYPE, MARK_NOTE]
    return [f"レースの型: {found.text()}", *aimed_lines(sheet), *single_lines(sheet), MARK_NOTE]


def aimed_lines(sheet: RaceSheet) -> list[str]:
    """単勝の狙い馬（close_value.py。南関東・高知ファイナル・交流重賞）の行と、その選び方の単勝の過去の成績の行。狙い馬のいないレースには出さない。

    期待値の数字は文に入れない（買い目の根拠の期待値・全頭の表の単勝の期待値とは別の計算なので、並ぶと食い違って見える）。
    """
    made = sheet.decision
    aimed = close_value.pick(sheet.horses, made.target, made.race_id)
    if aimed is None:
        return []
    rule = close_value.rule_of(made.target, made.race_id)
    head = f"{top_single.AIMED}: {aimed}番（{rule.means}）"
    records = [sheet.single_records.get(top_single.aimed_key(top_single.AIMED, rule.place))]          # 競馬場だけの決まりのレースには、その決まりの成績
    if aimed_bets(sheet):          # 複勝の成績は、狙い馬の買い目のある対象にだけ出す
        records.append(sheet.single_records.get(top_single.aimed_key(top_single.AIMED_PLACE, rule.place)))
    return [head, *(record for record in records if record)]


def aimed_bets(sheet: RaceSheet) -> list[tuple[str, int, int, int, int]]:
    """狙い馬の買い目（南関東。close_value.bets）。決めた方式の買い目（``sheet.decision.bets``）とは別の買い目で、見送りのレースにも出る。"""
    return close_value.bets(sheet.horses, sheet.decision.target, sheet.sold, sheet.decision.race_id)


def aimed_bet_lines(sheet: RaceSheet) -> list[str]:
    """狙い馬の買い目の1行。例「狙い馬の買い目: 単勝 6番・複勝 6番 各 100円（合計 200円。上の買い目とは別に、単勝の狙い馬で買う分）」。無ければ空。

    決めた方式の買い目に同じ買い目（その馬の単勝）があれば、重なることと、合わせた額を添える（どちらの買い目も減らさない。成績は別々に数える）。
    """
    bets = aimed_bets(sheet)
    if not bets:
        return []
    names = "・".join(f"{ticket} {number}番" for ticket, number, *_ in bets)
    own = {tuple(bet[:4]): bet[4] for bet in sheet.decision.bets}
    twice = "".join(f"。{bet[0]} {bet[1]}番は上の買い目にもあるので、合わせて {bet[4] + own[tuple(bet[:4])]:,}円" for bet in bets if tuple(bet[:4]) in own)
    return [f"{AIMED_BETS}: {names} 各 {bets[0][4]:,}円（合計 {sum(bet[4] for bet in bets):,}円。{AIMED_BETS_NOTE}{twice}）"]


def single_lines(sheet: RaceSheet) -> list[str]:
    """◎ の単勝の過去の成績の1行（同じ型で、単勝も買った ◎ か、買わなかった ◎ か）。数えた値が無ければ出さない。

    ◎ が単勝の狙い馬のレースには出さない（成績は、狙い馬の行が言う）。
    """
    found = sheet.race_kind
    if found is None or close_value.pick(sheet.horses, sheet.decision.target, sheet.decision.race_id) == found.top:
        return []
    record = sheet.single_records.get(top_single.key(found.name, top_single.bought(sheet.decision, found.top)))
    return [record] if record else []


def named(sheet: RaceSheet, mark: str) -> str:
    names = sheet.horses.set_index("horse_no")["name"]
    return "・".join(f"{number}番 {names[number]}" for number in sheet.marked(mark))


def grade_text(made: decision.Decision) -> str:
    """推奨度と、それが表しているもの。代わりの買い目の推奨度は、いちばん下の段に固定されている。"""
    if made.kind == decision.SKIP:
        return decision.SKIP
    return f"{made.confidence}（{'代わりの買い目' if made.kind == decision.FALLBACK else GRADE_MEANS[made.target]}）"


def text(sheet: RaceSheet) -> str:
    """通知の文。検査に通らなければ BadSheet。"""
    found = sheet.problems()
    if found:
        raise BadSheet(f"{sheet.venue} {sheet.number}R: {'／'.join(found)}")
    made = sheet.decision
    grade = grade_text(made)
    rough = f"{made.target}の中では{sheet.roughness.text()}" if sheet.roughness else "－（オッズが無い）"
    head = [f"**{sheet.venue} {sheet.number}R {sheet.name}** {sheet.post} 発走｜{made.target}",
            f"推奨度 {grade}・荒れやすさ {rough}・オッズ {sheet.odds_time + ' の発表分' if sheet.odds_time else 'なし'}"]
    tail = [f"{title}: {named(sheet, mark) or 'なし'}" for title, mark in (("注意する人気馬", "消"), ("注目の穴馬", "☆"))]
    return "\n".join([*head, *type_lines(sheet), *horse_lines(sheet), *bet_part(sheet), *tail, *([sheet.record] if sheet.record else [])])
