"""表の画像の買い目の欄（``BetFooter``）を、描く行（``FooterLine``）の並びにする。"""

from __future__ import annotations

from PIL import ImageDraw

from 今週の予想.bet_group import BetGroup

from 発走前の通知 import image_style as style
from 発走前の通知.bet_footer import BetFooter
from 発走前の通知.footer_line import FooterLine

#: 表の形の行の列の幅（px）: 券種・点数・金額。形は残りの幅。
TICKET_W = 88
POINTS_W = 76
AMOUNT_W = 150
#: 字と字の間（px）。
GAP = 14
#: 字の大きさ（px）。
FONT_SIZE = 22
#: 買い目の行を折り返す区切り（組の間の「・」と、金額の前の「  」）。
_SEPARATORS = ("・", "  ")
#: 合計の行の名前。
_TOTAL = "合計"


class FooterLayout:
    """買い方ごとの買い目（``BetFooter.groups``。中央）は、買い方ごとに 見出しの行（買い方の名前・理由・点数・金額）→ 券種と形ごとの1行
    （券種・形・点数・1点の金額。同じ券種が続く行は券種を繰り返さない）を並べ、最後に合計の行。買い方の区切りと合計の前に細い線を引く。
    行だけの買い目（``BetFooter.lines``。地方・ばんえい）は、1行ずつ（長ければ括弧の外の区切りで折り返す）と合計。
    どちらも、添える理由は幅で折り返して最後に並べる。買い目が無ければ「なし」と理由。

    ``width`` は買い目の欄の文の幅（札の右から画像の右の余白まで）。
    """

    def __init__(self, draw: ImageDraw.ImageDraw, width: int) -> None:
        self._draw = draw
        self._width = width

    def lines(self, footer: BetFooter) -> list[FooterLine]:
        notes = [FooterLine(part, style.DIM, False) for note in footer.notes for part in self._wrap_chars(f"・{note}", False, self._width)]
        if footer.none:
            return [FooterLine("なし", style.DIM, True), *notes]
        if footer.groups:
            return [*self._grouped(footer.groups), *notes]
        lines = [FooterLine(piece, style.TEXT, True) for line in footer.lines for piece in self._wrapped_line(line)]
        if footer.total:
            lines.append(FooterLine(footer.total, style.GOLD, True))
        return lines + notes

    # --- 買い方ごとの買い目（表の形） -------------------------------------------------------------

    def _grouped(self, groups: tuple[BetGroup, ...]) -> list[FooterLine]:
        lines = [line for index, group in enumerate(groups) for line in self._group(group, rule=index > 0)]
        points, yen = sum(group.points for group in groups), sum(group.yen for group in groups)
        return [*lines, FooterLine(_TOTAL, style.GOLD, True, points=f"{points}点", amount=f"{yen:,}円", rule=True)]

    def _group(self, group: BetGroup, *, rule: bool) -> list[FooterLine]:
        """見出しの行（理由が名前の右に収まらなければ、次の行から）と、券種と形ごとの行。"""
        room = self._width - AMOUNT_W - POINTS_W - GAP * 3 - self._length(group.name, True)
        beside = self._length(group.note, False) <= room
        head = FooterLine(group.name, style.GOLD, True, aside=group.note if beside else "", points=f"{group.points}点",
                          amount=f"{group.yen:,}円", rule=rule)
        below = [] if beside else [FooterLine(part, style.DIM, False) for part in self._wrap_chars(group.note, False, self._width)]
        rows: list[FooterLine] = []
        shown = ""
        for row in group.rows:
            first, *rest = self._wrap(row.shape, False, self._width - TICKET_W - AMOUNT_W - POINTS_W - GAP)
            rows.append(FooterLine(first, style.TEXT, False, head=row.ticket_type if row.ticket_type != shown else "",
                                   points=f"{row.points}点", amount=row.amount, indented=True))
            rows += [FooterLine(part, style.TEXT, False, indented=True) for part in rest]
            shown = row.ticket_type
        return [head, *below, *rows]

    # --- 行だけの買い目 ---------------------------------------------------------------------------

    def _wrapped_line(self, line: str) -> list[str]:
        """区切りで折り返し、区切りが無くて収まらない行は字で折り返す。"""
        return [piece for part in self._wrap(line, True, self._width)
                for piece in (self._wrap_chars(part, True, self._width) if self._length(part, True) > self._width else [part])]

    # --- 折り返し ---------------------------------------------------------------------------------

    def _wrap(self, line: str, bold: bool, max_width: int) -> list[str]:
        """括弧の外の「・」と「  」（金額の前）の区切りで折り返す。2行目からは先頭の語（券種の名前・形の名前）のぶん字下げする。"""
        head, _, body = line.partition(" ")
        if not body:
            return [head]
        rows: list[str] = []
        current = head
        for separator, part in self._parts(body):
            candidate = f"{current} {part}" if current == head else f"{current}{separator}{part}"
            if self._length(candidate, bold) <= max_width or current == head:
                current = candidate
                continue
            rows.append(current)
            current = f"{'　' * len(head)} {part}"
        rows.append(current)
        return rows

    @staticmethod
    def _parts(body: str) -> list[tuple[str, str]]:
        """（前の区切り, 部分）の並び。括弧（（）の中の「・」では分けない（「期待値 1.18・オッズ 10.9」）。"""
        parts: list[tuple[str, str]] = []
        depth, start, separator, index = 0, 0, "", 0
        while index < len(body):
            char = body[index]
            if char in "（(":
                depth += 1
            elif char in "）)":
                depth = max(0, depth - 1)   # 行の頭（券種の名前）の側で開いた括弧の閉じは数えない（例 ``単勝（1点 計 2,000円）: …``）
            elif depth == 0 and body.startswith(_SEPARATORS, index):
                found = next(mark for mark in _SEPARATORS if body.startswith(mark, index))
                parts.append((separator, body[start:index]))
                separator, start = found, index + len(found)
                index = start
                continue
            index += 1
        parts.append((separator, body[start:]))
        return parts

    def _wrap_chars(self, text: str, bold: bool, max_width: int) -> list[str]:
        """区切りの無い文（理由）を、幅に収まるよう字で折り返す。2行目からは1字下げる。"""
        rows: list[str] = []
        current = ""
        for char in text:
            if current and self._length(current + char, bold) > max_width:
                rows.append(current)
                current = f"　{char}"
            else:
                current += char
        rows.append(current)
        return rows

    def _length(self, text: str, bold: bool) -> float:
        return self._draw.textlength(text, font=style.font(FONT_SIZE, bold=bold))
