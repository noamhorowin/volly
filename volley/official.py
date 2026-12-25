"""official.py - the official set scores of a match, from its page on the site of the Israel volleyball association.

    python official.py 63Rzde                                          prints 25:15,25:18,25:22   (us:them)
    python auto.py ... --game 63Rzde                                   checks every run with it

The code is the end of the address of the match: https://www.iva.org.il/game-zone/?GameId=63Rzde
auto.py first counts the score from the video alone, writes both results into the report, and only then uses the
official score to correct its list of rallies. So every report shows how far the program can be trusted on that match.
"""
import html, re, sys, urllib.request

PAGE = "https://www.iva.org.il/game-zone/?GameId="


def set_scores(game, team="רמת אביב", page=None):
    """[(our points, their points), ...] of every set; [] when the page has no such table or no such team."""
    if page is None:
        q = urllib.request.Request(PAGE + game.strip().split("GameId=")[-1], headers={"User-Agent": "volly match statistics"}); page = urllib.request.urlopen(q, timeout=30).read().decode("utf-8", "replace")
    page = re.sub(r"(?s)<(script|style).*?</\1>", " ", page); T = [html.unescape(t).strip() for t in re.split(r"<[^>]*>", page)]; T = [t for t in T if t]
    if "תוצאה לפי מערכות" not in T:
        return []
    rows = []
    for t in T[T.index("תוצאה לפי מערכות") + 1:]:
        if t.isdigit() and rows:
            rows[-1][1].append(int(t))
        elif len(rows) == 4:                                  # heading, "total", two teams
            break
        elif not t.isdigit():
            rows.append((t, []))
    rows = [(n, v[:-1] if len(v) > 1 and v[-1] == sum(v[:-1]) else v) for n, v in rows[1:] if v]
    if len(rows) != 2 or len(rows[0][1]) != len(rows[1][1]) or sum(team in n for n, _ in rows) != 1:
        return []
    us = [team in n for n, _ in rows].index(True); return list(zip(rows[us][1], rows[1 - us][1]))


def text(scores):
    return ",".join(f"{a}:{b}" for a, b in scores)


if __name__ == "__main__":
    print(text(set_scores(*sys.argv[1:3])) or "no set scores on the page")
