import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from hkracing.commentform import RX, _flags, add_comment_features
from hkracing.corunning import parse as parse_corunning
from hkracing.incidents import parse as parse_incidents

PAGES = Path(__file__).parent / "pages"


def _page(name):
    return gzip.decompress((PAGES / name).read_bytes()).decode("utf-8")


def test_parse_corunning_old_and_new():
    old = parse_corunning(_page("corunning_2017-01-01_R2.html.gz"))
    assert len(old) == 14
    assert old[0] == {"horse_id": "HK_2014_T099", "placing": "1",
                      "comment": "Shared the lead, clocked slow sectionals, ran on strongly to win."}
    new = parse_corunning(_page("corunning_2026-12-23_R2.html.gz"))
    assert len(new) == 12 and new[0]["horse_id"] == "HK_2025_L241"
    assert new[0]["comment"].startswith("Tracked leaders against rail")


def test_parse_corunning_pending_page_has_no_comments():
    rows = parse_corunning(_page("corunning_pending.html.gz"))
    assert rows and not any(r["comment"] for r in rows)


def test_parse_incidents_table():
    fmt, inc = parse_incidents(_page("results_2025-07-16_HV_R1.html.gz"), {})
    assert fmt == "table" and len(inc) == 12
    assert inc["HK_2022_H108"] == "Sent for sampling post-race."


def test_parse_incidents_paragraph_attributes_subjects():
    names = {"MASSIVE MOVE": "mm", "BOND ELEGANCE": "be", "AMAZING MOMENT": "am", "BELOVED": "bl",
             "WINNING CONTROLLER": "wc", "GENTILIS": "ge", "EMPIRE OF MONGOLIA": "em", "PEACE COMBINATION": "pc",
             "TEN SPEED": "ts", "EXPONENTS": "ex"}
    fmt, inc = parse_incidents(_page("results_2017-01-01_ST_R2.html.gz"), names)
    assert fmt == "paragraph"
    assert "slow to begin" in inc["bl"] and "slow to begin" in inc["wc"]      # "A and B were slow to begin"
    assert "GENTILIS shifted out" in inc["ge"] and "em" not in inc            # object of the sentence: not
    assert "veterinary inspection" in inc["ts"]


def test_flag_regexes():
    hit = lambda k, t: bool(RX[k].search(t))
    assert hit("trouble", "Rail position in mid-field, lack room 400M, little dash 300M.")
    assert hit("wide", "Tracked pace out wide without cover, weakened final 200m.")
    assert not hit("wide", "Taken back from a wide draw, raced at rear.")
    assert hit("start", "Slowly away, raced at rear.")
    assert hit("pace_bad", "Midfield, not suited by the slow tempo, little dash 200M.")
    assert not hit("pace_good", "Midfield, not suited by the slow tempo.")
    assert hit("pace_good", "Pushed forward, benefited by the slow tempo, closed off strongly.")
    assert hit("vet", "Weakened thereafter. (Bled.)") and not hit("vet", "Stumbled leaving stalls.")


def test_add_comment_features_uses_previous_run_only():
    df = pd.DataFrame({
        "race_id": ["r1", "r2", "r3"], "horse_id": ["h", "h", "h"], "season": ["2020/21"] * 3,
        "fig": [80.0, 85.0, 70.0], "fig_last": [np.nan, 80.0, 85.0], "lbw_last": [5.0, 10.0, 1.0],
        "won": [0.0, 1.0, 0.0], "p_market": [0.1, 0.1, 0.1], "days": [np.nan, 14, 21]})
    runs = pd.DataFrame({"race_id": ["r1", "r2"], "horse_id": ["h", "h"],
                         "comment": ["Slowly away, short of room 300M, ran on well.", "Led, weakened final 200m."],
                         "incident": [None, "Bled from both nostrils."]})
    out = add_comment_features(df, runs)
    assert out.cr_has_last.tolist() == [0, 1, 1]
    assert out.cr_trouble_last.tolist() == [0, 1, 0]
    assert out.cr_start_last.tolist() == [0, 1, 0]
    assert out.cr_weak_last.tolist() == [0, 0, 1]
    assert out.cr_vet_last.tolist() == [0, 0, 1]
    assert out.cr_excuse_x_lbw.tolist() == [0, 2.0, 0]
    assert out.cr_excuse3.tolist() == [0, 1.0, 0.5]
    assert (_flags(runs).excuse.tolist()) == [1.0, 0.0]
