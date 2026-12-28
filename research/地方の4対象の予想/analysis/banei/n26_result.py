"""結果.md を組み立てる（文章はここに書き、表は 10-決めた形・11-比べの表・02-今の方式・12-印の付け替え から貼る）。 n26_result.py"""

from __future__ import annotations


import runs



def body(name: str) -> str:
    """見出しを1段下げて貼る。"""
    lines = (runs.FOLDER / name).read_text(encoding="utf-8").splitlines()
    return "\n".join(f"#{line}" if line.startswith("#") else line for line in lines if not line.startswith("Plan("))


def main() -> None:
    parts = [(runs.FOLDER / "結果の文章.md").read_text(encoding="utf-8")]
    for title, name in (("付表1: 決めた形の成績（発走 14 分前・主な成績）", "10-決めた形-K14.md"), ("付表2: 決めた形の成績（発走 12 分前・2番目）", "10-決めた形-K12.md"), ("付表3: 比べの表", "11-比べの表.md"), ("付表4: 今の方式", "02-今の方式.md"), ("付表5: 印の付け替えの前と後", "12-印の付け替え.md")):
        parts += [f"# {title}", "", body(name), ""]
    (runs.FOLDER / "結果.md").write_text("\n".join(parts), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
