"""HKJC "Comments on Running": one short race-reading comment per runner, per race.

    python -m hkracing.corunning fetch [--since 2016-09-01] [--newest-first]   # fill the page cache
    python -m hkracing.corunning load                                          # parse the cache into the DB

Page: corunning?date=YYYY/MM/DD&raceno=N (older dates redirect to /archive/corunning?date=YYYYMMDD&...).
The table has Placing, Horse No, Horse Name (brand), Jockey, Gear, Comment, and each horse links to its
horseid. Comments are published a few days after the meeting; until then every row reads "No Comments on
Running information for this horse." Such pages are dropped from the cache so a later run fetches them again.
A date with no race on it returns a "No information." page; a page whose horses don't match our runners for
that race is not loaded.
"""
from __future__ import annotations

import argparse
import logging
import re
import sqlite3
from pathlib import Path

from bs4 import BeautifulSoup

from .fetch import Fetcher, page_url

log = logging.getLogger("hkracing.corunning")

NO_COMMENT = "No Comments on Running information"

SCHEMA = """
CREATE TABLE IF NOT EXISTS running_comments (
    race_id   TEXT NOT NULL,
    horse_id  TEXT NOT NULL,
    placing   TEXT,
    comment   TEXT,
    PRIMARY KEY (race_id, horse_id)
);
"""


def corunning_url(race_date: str, race_no: int) -> str:
    return page_url("corunning", date=race_date.replace("-", "/"), raceno=race_no)


def parse(html: str) -> list[dict]:
    """Rows of the comments table: horse_id, placing, comment ('' when not yet published)."""
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows or "Comment" not in rows[0].get_text():
            continue
        out = []
        for tr in rows[1:]:
            cells = tr.find_all("td")
            a = tr.find("a", href=re.compile(r"horseid=", re.I))
            if len(cells) < 6 or a is None:
                continue
            horse_id = re.search(r"horseid=([^&]+)", a["href"], re.I).group(1)
            comment = cells[5].get_text(" ", strip=True)
            out.append({"horse_id": horse_id, "placing": cells[0].get_text(strip=True),
                        "comment": "" if comment.startswith(NO_COMMENT) else comment})
        return out
    return []


def _races(conn: sqlite3.Connection, since: str, newest_first: bool) -> list[tuple[str, str, int]]:
    order = "DESC" if newest_first else "ASC"
    return conn.execute(f"""SELECT r.race_id, m.race_date, r.race_no FROM races r JOIN meetings m USING (meeting_id)
                            WHERE m.race_date >= ? ORDER BY m.race_date {order}, r.race_no""", (since,)).fetchall()


def fetch_all(conn: sqlite3.Connection, fetcher: Fetcher, since: str = "2016-09-01",
              newest_first: bool = True) -> dict:
    stats = {"pages": 0, "live": 0, "pending": 0}
    for race_id, race_date, race_no in _races(conn, since, newest_first):
        url = corunning_url(race_date, race_no)
        before = fetcher.live_requests
        rows = parse(fetcher.get(url))
        stats["pages"] += 1
        stats["live"] += fetcher.live_requests - before
        if rows and not any(r["comment"] for r in rows):
            fetcher.cache_path(url).unlink(missing_ok=True)  # not published yet: fetch again next time
            stats["pending"] += 1
        if stats["pages"] % 200 == 0:
            log.info("%s %s", race_id, stats)
    return stats


def load(conn: sqlite3.Connection, fetcher: Fetcher, since: str = "2016-09-01") -> dict:
    """Parse cached pages (never fetches) into running_comments, checking horses against our runners."""
    conn.executescript(SCHEMA)
    stats = {"races": 0, "loaded": 0, "missing": 0, "mismatch": 0, "rows": 0}
    runners: dict[str, set[str]] = {}
    for race_id, horse_id in conn.execute("SELECT race_id, horse_id FROM runners"):
        runners.setdefault(race_id, set()).add(horse_id)
    for race_id, race_date, race_no in _races(conn, since, False):
        stats["races"] += 1
        path = fetcher.cache_path(corunning_url(race_date, race_no))
        if not path.exists():
            stats["missing"] += 1
            continue
        rows = [r for r in parse(fetcher.get(corunning_url(race_date, race_no))) if r["comment"]]
        ours = runners.get(race_id, set())
        if not rows or not {r["horse_id"] for r in rows} <= ours:
            stats["mismatch"] += 1
            continue
        conn.executemany("INSERT OR REPLACE INTO running_comments VALUES (?, ?, ?, ?)",
                         [(race_id, r["horse_id"], r["placing"], r["comment"]) for r in rows])
        stats["loaded"] += 1
        stats["rows"] += len(rows)
    conn.commit()
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="hkracing.corunning")
    ap.add_argument("action", choices=["fetch", "load"])
    ap.add_argument("--db", default="data/hkracing.db")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--since", default="2016-09-01")
    ap.add_argument("--oldest-first", action="store_true")
    ap.add_argument("--delay", type=float, default=3.0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    conn = sqlite3.connect(args.db)
    fetcher = Fetcher(Path(args.cache), delay=args.delay)
    if args.action == "fetch":
        print(fetch_all(conn, fetcher, args.since, not args.oldest_first))
    else:
        print(load(conn, fetcher, args.since))


if __name__ == "__main__":
    main()
