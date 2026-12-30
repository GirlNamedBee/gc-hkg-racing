"""Stewards' Racing Incident Reports, parsed from the cached results pages (no fetching).

    python -m hkracing.incidents        # fills race_incidents from data/cache

Two page formats. Newer pages have a table with one row per horse (Pla., Horse No., Horse, Incident) and a
horseid link. Older pages have one paragraph for the race, a sentence or two per incident, with horses named in
capitals. There each sentence goes to the horse it is about: the first runner named in it (the stewards write
"X was steadied away from the heels of Y"), and to every runner named when it is a veterinary or welfare
sentence. Sentences about the jockey only (reprimands, fines) are dropped.

The report on the page is the one in force when we cached it; HKJC marks same-night reports as interim.
"""
from __future__ import annotations

import argparse
import logging
import re
import sqlite3
from pathlib import Path

from bs4 import BeautifulSoup

from .fetch import Fetcher, page_url

log = logging.getLogger("hkracing.incidents")

SCHEMA = """
CREATE TABLE IF NOT EXISTS race_incidents (
    race_id   TEXT NOT NULL,
    horse_id  TEXT NOT NULL,
    incident  TEXT,
    fmt       TEXT,                 -- table / paragraph
    PRIMARY KEY (race_id, horse_id)
);
"""

_VET = re.compile(r"veterinar|lame|bled|blood|heart|cardiac|respirat|sound|distress|injur|abrasion|"
                  r"comfortable in its action|cast a plate|spread a plate|lost a plate|blistering", re.I)


def results_url(race_date: str, venue: str, race_no: int) -> str:
    return page_url("localresults", racedate=race_date.replace("-", "/"), Racecourse=venue, RaceNo=race_no)


def parse(html: str, names: dict[str, str]) -> tuple[str, dict[str, str]]:
    """(format, {horse_id: incident text}). `names` maps upper-case horse name -> horse_id for the race."""
    start = html.find('<div class="race_incident_report')
    if start < 0:
        return "none", {}
    end = html.find("</div>", start)
    box = BeautifulSoup(html[start:end + 6], "lxml").select_one(".race_incident_report")
    if box is None:
        return "none", {}
    out: dict[str, list[str]] = {}
    table = box.find("table")
    if table is not None:
        for tr in table.find_all("tr"):
            a = tr.find("a", href=re.compile(r"horseid=", re.I))
            tds = tr.find_all("td")
            if a is None or len(tds) < 4:
                continue
            hid = re.search(r"horseid=([^&]+)", a["href"], re.I).group(1)
            text = tds[3].get_text(" ", strip=True)
            if text:
                out.setdefault(hid, []).append(text)
        return "table", {k: " ".join(v) for k, v in out.items()}
    para = box.select_one(".info_p")
    if para is None:
        return "none", {}
    # Longest names first so "SUPER JOY" does not also match inside "SUPER JOY TREASURE".
    pats = sorted(names, key=len, reverse=True)
    rx = re.compile(r"(?<![A-Z'])(" + "|".join(re.escape(n) for n in pats) + r")(?![A-Z'])") if pats else None
    chunks = [c for c in (s.strip() for s in para.get_text("\n").split("\n")) if c]
    for chunk in chunks:
        for sent in re.split(r"(?<=\.)\s{1,3}(?=[A-Z])", chunk):
            if rx is None:
                break
            ms = list(rx.finditer(sent))
            if not ms:
                continue
            found = list(dict.fromkeys(m.group(1) for m in ms))
            # The subject can be a list: "BELOVED and WINNING CONTROLLER were slow to begin."
            subject = [ms[0].group(1)]
            for a, b in zip(ms, ms[1:]):
                if sent[a.end():b.start()] not in (" and ", ", ", ", and "):
                    break
                subject.append(b.group(1))
            targets = found if _VET.search(sent) else list(dict.fromkeys(subject))
            for n in targets:
                out.setdefault(names[n], []).append(sent)
    return "paragraph", {k: " ".join(v) for k, v in out.items()}


def load(conn: sqlite3.Connection, fetcher: Fetcher) -> dict:
    conn.executescript(SCHEMA)
    names: dict[str, dict[str, str]] = {}
    for race_id, horse_id, name in conn.execute(
            "SELECT u.race_id, u.horse_id, h.name FROM runners u JOIN horses h USING (horse_id)"):
        if name:
            names.setdefault(race_id, {})[name.upper().strip()] = horse_id
    stats = {"races": 0, "missing": 0, "table": 0, "paragraph": 0, "none": 0, "rows": 0}
    rows = []
    for race_id, race_date, venue, race_no in conn.execute(
            "SELECT r.race_id, m.race_date, m.venue, r.race_no FROM races r JOIN meetings m USING (meeting_id)"):
        stats["races"] += 1
        url = results_url(race_date, venue, race_no)
        if not fetcher.cache_path(url).exists():
            stats["missing"] += 1
            continue
        fmt, inc = parse(fetcher.get(url), names.get(race_id, {}))
        stats[fmt] += 1
        if stats["races"] % 1000 == 0:
            log.info("%s %s", race_id, stats)
        rows += [(race_id, hid, text, fmt) for hid, text in inc.items()]
    conn.execute("DELETE FROM race_incidents")
    conn.executemany("INSERT OR REPLACE INTO race_incidents VALUES (?, ?, ?, ?)", rows)
    conn.commit()
    stats["rows"] = len(rows)
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="hkracing.incidents")
    ap.add_argument("--db", default="data/hkracing.db")
    ap.add_argument("--cache", default="data/cache")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print(load(sqlite3.connect(args.db), Fetcher(Path(args.cache))))


if __name__ == "__main__":
    main()
