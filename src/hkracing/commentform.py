"""Features from the race-reading comments on a horse's earlier runs: HKJC's Comments on Running
(hkracing.corunning) and the stewards' Racing Incident Reports (hkracing.incidents).

    comment_runs(conn)                 -> DataFrame, one row per run that has either text
    add_comment_features(df, runs)     -> df with COMMENT_FEATURES added (call on build_features' output)

Tested 2026-12-30 (walk-forward 2020/21-2026/27, 5,373 races): none of these add to the final odds or to the
current features, so they are not in FEATURES and build_features does not compute them.

Each earlier run's text is reduced to flags (regexes below). Per starter, from its previous run:

    cr_has_last       1 if that run has a comment on running
    cr_trouble_last   short of room, blocked, held up, steadied, checked, no clear run ...
    cr_wide_last      3+ wide, without cover, very wide on the turn
    cr_start_last     slow away, began awkwardly, bumped or crowded at the start
    cr_pace_bad_last  not suited / harmed by the pace or tempo
    cr_pace_good_last suited / favoured / benefited by the pace or tempo
    cr_keen_last      keen, over-racing, hung, lay in/out, green
    cr_runon_last     ran on well, finished strongly, dashed well ...
    cr_weak_last      weakened, dropped out, no extra, one-paced, never a factor ...
    cr_vet_last       bled, lame, irregular heart rhythm, respiratory (comments or stewards)
    inc_trouble_last  trouble or a bad start in the stewards' report
    inc_trial_last    the stewards ordered a barrier trial before the horse races again
    cr_excuse_last    any of trouble / wide / start / pace_bad (comment or stewards)
    cr_excuse_x_lbw   cr_excuse_last × lengths beaten last start / 5 (an excuse matters more after a bad run)
    cr_excuse3        excuses in the last 3 runs (mean of cr_excuse over runs that have text)
    cr_text_fig       learned: predicted change in speed figure from the last run to this one, from the words of
                      the last run's comment and stewards' report (ridge on TF-IDF 1-2 grams). Fitted walk-forward:
                      for a starter in season S, only on starters before season S.
    cr_text_mkt       learned the same way: predicted (won − market probability) × 100 from the last run's text,
                      i.e. whether horses with this kind of comment beat their odds next time.

HKJC publishes comments on running a few days after the meeting, so for a horse backing up within about a week
its last comment may not be out yet at pricing time; see `pending_share`.
"""
from __future__ import annotations

import logging
import re
import sqlite3

import numpy as np
import pandas as pd

log = logging.getLogger("hkracing.commentform")

FLAG_FEATURES = ["cr_has_last", "cr_trouble_last", "cr_wide_last", "cr_start_last", "cr_pace_bad_last",
                 "cr_pace_good_last", "cr_keen_last", "cr_runon_last", "cr_weak_last", "cr_vet_last",
                 "inc_trouble_last", "inc_trial_last", "cr_excuse_last", "cr_excuse_x_lbw", "cr_excuse3"]
TEXT_FEATURES = ["cr_text_fig", "cr_text_mkt"]
COMMENT_FEATURES = FLAG_FEATURES + TEXT_FEATURES

_PACE = r"(?:slow|fast|strong|quick|moderate|genuine|steady|muddling|solid|good|furious|hot|sedate)"
_PACE_N = r"(?:pace|tempo|sectionals?|speed)"
RX = {
    "trouble": re.compile(
        r"short of room|lack(?:ed)? (?:of )?room|tight (?:for )?room|not (?:much|enough) room|no room|"
        r"(?:find|found|finding) (?:much |no )?room|ran out of room|crowded(?! (?:for room )?(?:at |shortly after )?(?:the )?start)|"
        r"blocked|no clear run|(?:unable|failed|could not|couldn't) to (?:secure|obtain|find|get) (?:a )?clear run|"
        r"(?:unable to|could not|couldn't) be ridden out|had to wait|held up(?! last)|checked|hampered|steadied|"
        r"forced to steady|awkwardly placed|tightened|squeezed|shuffled|boxed in|nowhere to go|clipped heels|"
        r"interfered|denied (?:a )?(?:clear )?run|in traffic|traffic problems|restricted room|"
        r"inconvenienced|taken out|carried (?:out|wide)|pushed out|bumped (?:\d+\s*m\b|in the straight|in straight|"
        r"near|approaching|passing|turning|on the turn)", re.I),
    "wide": re.compile(
        r"\b(?:3|4|5|6|three|four|five|six)[- ](?:wide|deep)\b|without cover|no cover|trapped wide|caught wide|"
        r"(?:very |extremely )?widest (?:turn|into|on|around|in|rounding|throughout)|very wide (?:turn|into|on|around|in|rounding|throughout)|"
        r"covered (?:extra|a lot of|plenty of) ground|forced wide|carried wide|ran wide", re.I),
    "start": re.compile(
        r"slow(?:ly)? (?:away|to begin|into stride|out|start|to jump|to stride)|missed the (?:start|break|kick)|dwelt|"
        r"began awkwardly|jumped awkwardly|awkward(?:ly)? (?:away|start|leaving|out)|stumbled|blundered|reared|"
        r"lost ground at (?:the )?start|very slow|slightly slow|"
        r"(?:bumped|crowded|made contact|hampered|squeezed|checked)(?: for room)? (?:at |shortly after |soon after |leaving |out of )?(?:the )?(?:start|stalls|gates|jump)|"
        r"bumped on jumping|on jumping (?:became unbalanced|was bumped)|jumped only fairly|began only fairly|"
        r"jumped (?:out )?(?:left|right)|missed (?:the )?jump", re.I),
    "pace_bad": re.compile(
        rf"(?:not suited|harmed|disadvantaged|hindered|inconvenienced|hurt|hampered|compromised|unsuited) by (?:the |a )?{_PACE} {_PACE_N}|"
        rf"pace (?:was )?against|{_PACE} {_PACE_N} (?:did not|didn't|was not|wasn't) (?:suit|help|favour)|"
        rf"lack of (?:early )?{_PACE_N}", re.I),
    "pace_good": re.compile(
        rf"(?<!not )(?:suited|favoured|favored|benefited|benefitted|helped|aided|assisted|advantaged) by (?:the |a )?"
        rf"(?:advantageous )?{_PACE} {_PACE_N}|advantageous|{_PACE} {_PACE_N} (?:suited|helped|favoured)", re.I),
    "keen": re.compile(
        r"keen|over-?rac|pulled hard|pulling|fought (?:for (?:its |his )?head|the rider|hard)|hung (?:in|out|badly|left|right)|"
        r"lay(?:ing)? (?:in|out)|green|erratic|fiercely|refused to settle|did not settle|didn't settle|"
        r"shifted (?:in|out) (?:badly|abruptly)|over-?raced", re.I),
    "runon": re.compile(
        r"ran on (?:well|strongly|nicely|gamely|best|really well|very well|powerfully|resolutely)|"
        r"finished (?:off )?(?:well|strongly|very strongly|nicely|fast|powerfully|really well|very well)|"
        r"dashed (?:well|home)|closed (?:off )?(?:well|strongly|fast)|flew home|(?:good|strong|fast|powerful) late|"
        r"quickened (?:well|nicely|smartly)|stayed on (?:well|strongly)|kept on (?:well|strongly)|nearest finish|"
        r"best work late|sustained (?:run|effort)|ran home (?:well|strongly)|good finish|strong finish", re.I),
    "weak": re.compile(
        r"weaken|dropped (?:off|away|back|out)(?! from)|faded|tired|gave ground|flattened|no extra|no impression|"
        r"never (?:a factor|a threat|involved|threatened|progressed|ran on|looked likely|dangerous|competitive|in contention)|"
        r"one[- ]pace|lack(?:ed)? (?:pace|turn of foot|dash|acceleration|speed)|(?:made )?no progress|"
        r"failed to (?:close|quicken|respond|run on|make)|limited response|(?:little|no) response|struggled|outpaced|"
        r"beaten (?:off|out)|tailed|empty|lost touch|stopped|capitulated|folded|(?:little|no) dash|"
        r"made no headway|no threat|never (?:went|got) on|disappointing|unacceptable", re.I),
    "vet": re.compile(
        r"(?<!no )\bbled\b|bleeding|lame|irregular heart|heart rhythm|cardiac arrhythmia|respiratory|epistaxis|"
        r"atrial fibrillation|injur|abrasion|lacerat|thumps|tied[- ]up|blood in|unsound|distressed|"
        r"heat stress|exhausted|lost (?:a|its|both) (?:front |hind )?(?:plate|shoe)|spread a plate|cast a plate|"
        r"pulled a shoe|displaced (?:its )?soft palate|choked|choking", re.I),
    "trial": re.compile(r"(?:official )?barrier trial|required to (?:trial|undergo)|"
                        r"subjected to an? (?:official )?(?:barrier trial|veterinary examination)", re.I),
}
_NO_FINDINGS = re.compile(r"no (?:significant |vet(?:erinary)? |abnormal )?findings|did not show any significant", re.I)


def comment_runs(conn: sqlite3.Connection) -> pd.DataFrame:
    """One row per (race, horse) with a comment on running and/or a stewards' incident entry."""
    have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    parts = []
    if "running_comments" in have:
        parts.append(pd.read_sql("SELECT race_id, horse_id, comment FROM running_comments", conn))
    if "race_incidents" in have:
        parts.append(pd.read_sql("SELECT race_id, horse_id, incident FROM race_incidents", conn))
    if not parts:
        return pd.DataFrame(columns=["race_id", "horse_id", "comment", "incident"])
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=["race_id", "horse_id"], how="outer")
    for col in ("comment", "incident"):
        if col not in out:
            out[col] = None
    return out


def _flags(runs: pd.DataFrame) -> pd.DataFrame:
    c = runs.comment.fillna("")
    i = runs.incident.fillna("")
    f = pd.DataFrame({"race_id": runs.race_id, "horse_id": runs.horse_id})
    f["has_cr"] = (c != "").astype(float)
    for k in ("trouble", "wide", "start", "pace_bad", "pace_good", "keen", "runon", "weak"):
        f[k] = c.str.contains(RX[k]).astype(float)
    vet_c = c.str.contains(RX["vet"]) & ~c.str.contains(_NO_FINDINGS)
    vet_i = i.str.contains(RX["vet"]) & ~i.str.contains(_NO_FINDINGS)
    f["vet"] = (vet_c | vet_i).astype(float)
    f["inc_trouble"] = (i.str.contains(RX["trouble"]) | i.str.contains(RX["start"])).astype(float)
    f["inc_trial"] = i.str.contains(RX["trial"]).astype(float)
    f["excuse"] = ((f.trouble + f.wide + f.start + f.pace_bad + f.inc_trouble) > 0).astype(float)
    f["has_text"] = ((c != "") | (i != "")).astype(float)
    f["text"] = (c + " | " + i).str.replace(r"\d+\s*[mM]\b", " NUMM ", regex=True) \
        .str.replace(r"\d+", " NUM ", regex=True)
    return f


def _text_model(df: pd.DataFrame, text: pd.Series, target: pd.Series, alpha: float = 30.0) -> np.ndarray:
    """Walk-forward ridge prediction of `target` from the previous run's text, one fit per season."""
    out = np.zeros(len(df))
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import Ridge
    except ImportError:  # optional: only the comment text scores need it
        log.warning("scikit-learn not installed: cr_text_* features left at 0")
        return out
    usable = text.str.len().gt(3)
    seasons = sorted(df.season.unique())
    for s in seasons[1:]:
        tr = usable & (df.season < s) & target.notna()
        te = usable & (df.season == s)
        if tr.sum() < 2000 or not te.any():
            continue
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=20, sublinear_tf=True)
        Xtr = vec.fit_transform(text[tr])
        y = target[tr].to_numpy()
        m = Ridge(alpha=alpha).fit(Xtr, y - y.mean())
        out[te.to_numpy()] = m.predict(vec.transform(text[te]))
        log.info("text model %s: %d training starters", s, tr.sum())
    return out


def add_comment_features(df: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """`df` must be sorted by date (as build_features leaves it) and carry fig, fig_last, lbw_last, season."""
    df = df.reset_index(drop=True)
    f = _flags(runs)
    cols = ["has_cr", "trouble", "wide", "start", "pace_bad", "pace_good", "keen", "runon", "weak", "vet",
            "inc_trouble", "inc_trial", "excuse", "has_text", "text"]
    d = df[["race_id", "horse_id"]].merge(f, on=["race_id", "horse_id"], how="left")
    for c in cols[:-1]:
        d[c] = d[c].fillna(0.0)
    d["text"] = d["text"].fillna("")
    h = d.groupby("horse_id", sort=False)
    prev = {c: h[c].shift(1) for c in cols}
    names = {"has_cr": "cr_has_last", "trouble": "cr_trouble_last", "wide": "cr_wide_last",
             "start": "cr_start_last", "pace_bad": "cr_pace_bad_last", "pace_good": "cr_pace_good_last",
             "keen": "cr_keen_last", "runon": "cr_runon_last", "weak": "cr_weak_last", "vet": "cr_vet_last",
             "inc_trouble": "inc_trouble_last", "inc_trial": "inc_trial_last", "excuse": "cr_excuse_last"}
    for src, dst in names.items():
        df[dst] = prev[src].fillna(0.0).to_numpy()
    df["cr_excuse_x_lbw"] = df.cr_excuse_last * df.lbw_last.clip(0, 15) / 5
    ex = d.excuse.where(d.has_text > 0)
    ex3 = ex.groupby(d.horse_id, sort=False).transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df["cr_excuse3"] = ex3.fillna(0.0).to_numpy()
    text_prev = prev["text"].fillna("").reset_index(drop=True)
    df["cr_text_fig"] = _text_model(df, text_prev, (df.fig - df.fig_last).clip(-30, 30))
    # Market residual: did horses with this kind of last comment win more often than their odds said?
    df["cr_text_mkt"] = 100 * _text_model(df, text_prev, df.won - df.p_market, alpha=300.0)
    df["cr_prev_text_known"] = prev["has_text"].fillna(0).to_numpy()
    return df


def pending_share(df: pd.DataFrame, days: int = 7) -> float:
    """Share of starters whose previous run was within `days` days (their last comment may be unpublished)."""
    return float((df.days <= days).mean())
