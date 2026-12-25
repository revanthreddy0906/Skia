"""Fetch the label catalogues, pick the week 1 stars and build the four-class label table.

Where each label comes from:

    transit   TOI table, disposition CP or KP (confirmed or known planet)
    eclipse   TESS eclipsing binary catalogue, or a TOI false positive whose follow-up
              notes say the target itself is an eclipsing or spectroscopic binary
    blend     TOI false positive whose follow-up notes say the dips are on a NEARBY or
              BACKGROUND star (NEB, BEB)
    other     TOI false alarms, and the strongest "dip" found on stars in neither
              catalogue (noise, spots, systematics)

Blend labels come from follow-up observers, not from a cut on the TESS centroid. The model
sees the centroid as an input, so labelling with it too would be circular.
"""

import re

import numpy as np
import pandas as pd

from .config import BTJD_OFFSET, CATALOG_DIR, MAX_PERIOD_D, MIN_PERIOD_D

TOI_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query="
    "select+tid,toi,tfopwg_disp,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,st_tmag+from+toi"
)
# Every published planet. A TOI can stay "PC" for a long time after its planet is confirmed.
PLANETS_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query="
    "select+pl_name,tic_id,pl_orbper,disc_year+from+pscomppars"
)
EB_URL = (
    "https://archive.stsci.edu/hlsps/tess-ebs/"
    "hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv"
)
# Same objects as the TOI table, plus the free-text follow-up comments.
EXOFOP_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"

SEED = 7
LABEL_COLUMNS = ["tic", "signal", "period_d", "t0_btjd", "dur_d", "depth_ppm", "label", "source"]


def _cached_csv(url: str, name: str) -> pd.DataFrame:
    path = CATALOG_DIR / name
    if not path.exists():
        df = pd.read_csv(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return pd.read_csv(path)


def load_toi() -> pd.DataFrame:
    """TOI table, one row per SIGNAL (a star can have several).

    Units: pl_orbper days, pl_tranmid full BJD, pl_trandurh HOURS, pl_trandep ppm.
    tfopwg_disp: CP/KP planet, FP/FA not a planet, PC/APC undecided.
    """
    return _cached_csv(TOI_URL, "toi.csv")


def load_planets() -> pd.DataFrame:
    """Confirmed planets: name, tic, period in days, discovery year."""
    df = _cached_csv(PLANETS_URL, "planets.csv").dropna(subset=["tic_id", "pl_orbper"])
    return pd.DataFrame({"name": df["pl_name"], "tic": df["tic_id"].str.removeprefix("TIC ").astype("int64"),
                         "period_d": df["pl_orbper"], "year": df["disc_year"]})


def load_ebs() -> pd.DataFrame:
    """TESS eclipsing binary catalogue (Prsa et al. 2022), sectors 1-26 only.

    Useful columns: tess_id, signal_id, bjd0, period, morph_coeff, prim_width_pf, sectors.
    Widths are in PHASE units: multiply by the period to get days.
    bjd0 is already BTJD (values run from about 1322 to 2142), although the catalogue's
    readme calls it "BJD". Do not subtract the offset from it.
    """
    return _cached_csv(EB_URL, "tess_ebs.csv")


def load_comments() -> pd.DataFrame:
    """TOI number and follow-up comment, from ExoFOP."""
    df = _cached_csv(EXOFOP_URL, "exofop_toi.csv")
    names = {c.lower().strip(): c for c in df.columns}
    comment = names.get("comments") or names.get("public comment") or names.get("comment")
    if "toi" not in names or comment is None:
        raise ValueError(f"ExoFOP changed its columns. It now has: {list(df.columns)}")
    return pd.DataFrame({"toi": df[names["toi"]].astype(float), "comment": df[comment].fillna("")})


def _tidy_toi(toi: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "tic": toi["tid"].astype("int64"),
        "signal": "TOI-" + toi["toi"].astype(str),
        "toi": toi["toi"].astype(float),
        "period_d": toi["pl_orbper"],
        "t0_btjd": toi["pl_tranmid"] - BTJD_OFFSET,
        "dur_d": toi["pl_trandurh"] / 24,
        "depth_ppm": toi["pl_trandep"],
        "disp": toi["tfopwg_disp"],
    })


def _tidy_ebs(ebs: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "tic": ebs["tess_id"].astype("int64"),
        "signal": "EB-" + ebs["tess_id"].astype(str) + "-" + ebs["signal_id"].astype(str),
        "period_d": ebs["period"],
        "t0_btjd": ebs["bjd0"],
        "dur_d": ebs["prim_width_pf"] * ebs["period"],
    })


def _usable(df: pd.DataFrame) -> pd.DataFrame:
    """Keep signals with a full ephemeris that one 27-day sector can show twice."""
    ok = np.isfinite(df[["period_d", "t0_btjd", "dur_d"]]).all(axis=1)
    ok &= df["period_d"].between(MIN_PERIOD_D, MAX_PERIOD_D)
    ok &= (df["dur_d"] > 0) & (df["dur_d"] < 0.5 * df["period_d"])
    return df[ok]


def select_targets(toi: pd.DataFrame, ebs: pd.DataFrame, n_each: int = 50) -> pd.DataFrame:
    """Pick the week 1 stars: n_each TOIs (half planets, half not) and n_each binaries.

    Return columns: tic, period_d, t0_btjd, dur_d, group ("toi_planet", "toi_fp" or "eb").
    A star in both catalogues is left out: its two labels may be about different signals.
    """
    t, e = _tidy_toi(toi), _tidy_ebs(ebs)
    both = set(t["tic"]) & set(e["tic"])
    t, e = _usable(t[~t["tic"].isin(both)]), _usable(e[~e["tic"].isin(both)])
    n_planets = n_each - n_each // 2
    groups = [
        ("toi_planet", t[t["disp"].isin(["CP", "KP"])], n_planets),
        ("toi_fp", t[t["disp"].isin(["FP", "FA"])], n_each // 2),
        ("eb", e, n_each),
    ]
    picked, used = [], set()
    for group, rows, n in groups:
        rows = rows[~rows["tic"].isin(used)].drop_duplicates("tic")
        rows = rows.sample(min(n, len(rows)), random_state=SEED).assign(group=group)
        used |= set(rows["tic"])
        picked.append(rows)
    columns = ["tic", "period_d", "t0_btjd", "dur_d", "group"]
    return pd.concat(picked)[columns].reset_index(drop=True)


_NEGATED = r"(?:no|not|without|cleared? (?:of|for)|rul(?:e|ed|es|ing) out)\s+(?:an?\s+|any\s+|all\s+)?"
_NEARBY = (
    r"\bN(?:P?C)?EBs?\b|\bBEBs?\b|\bNPCs?\b"
    r"|(?:nearby|neighbou?r(?:ing)?|background|blended)\s+(?:EB|eclipsing)"
    r"|(?:event (?:is )?on|(?:true|actual|correct) source (?:is|as|to be)) (?:TIC|nearby|neighbou?r)"
)
# SEB1 and SEB2: an eclipsing binary confirmed with spectra, one or two sets of lines.
_ON_TARGET = r"\bSE?B[123]\b|\bEBs?\b|eclipsing binar"
_VERDICT = r"\bretired\b|\bTF?O[FP]P?(?:WG)?\b|\bSG1 (?:confirm|f[io]nd|found|determined)"
_GUESS = r"possib|probab|likely|potential|\b(?:may|might|could|or|check|need\w*)\b|\?"
_FROM_TESS_PIXELS = r"centroid|offset|\bspoc\b|\bqlp\b"
_OTHER_STAR = r"\bTIC\b|\b\d{6,}\b"


def _read_part(text: str) -> set:
    text = re.sub(_NEGATED + r"(?:" + _NEARBY + "|" + _ON_TARGET + ")", " ", text, flags=re.I)
    found = {"blend"} if re.search(_NEARBY, text, re.I) else set()
    rest = re.sub(_NEARBY + r"\w*(?:\s+binar\w+)?", " ", text, flags=re.I)
    return found | ({"eclipse"} if re.search(_ON_TARGET, rest, re.I) else set())


def read_comment(comment: str) -> str | None:
    """'blend', 'eclipse' or None, from one follow-up comment on a false positive.

    A comment is a list of notes, often guesses first and the follow-up team's verdict last
    ("likely EB; retired as TFOP FP/NEB"). The verdict wins. Without one, only plain
    statements count: not guesses, and not judgements from the TESS pixels, which the model
    sees too. HEB (a binary bound to the target) and contradictions give None.
    """
    if re.search(r"\bHEBs?\b|hierarchical", comment, re.I):
        return None
    parts = re.split(r"[;\n]|\.\s", comment)
    verdict, stated = set(), set()
    for part in parts:
        found = _read_part(part)
        if re.search(_VERDICT, part, re.I):
            verdict |= found
        elif not re.search(_GUESS + "|" + _FROM_TESS_PIXELS, part, re.I):
            # "TIC 123 is an EB" is about another star, but does not say the dips are from it.
            stated |= found if not re.search(_OTHER_STAR, part) else found - {"eclipse"}
    found = verdict or stated
    return found.pop() if len(found) == 1 else None


def label_false_positives(fps: pd.DataFrame, ebs: pd.DataFrame) -> pd.DataFrame:
    """Add `label` and `source` to false positives (columns tic, period_d and comment)."""
    fps = fps.copy()
    fps["label"] = fps["comment"].map(read_comment)
    fps["source"] = np.where(fps["label"].isna(), "toi_fp", "toi_fp_comment")
    # A false positive at the same period (or its half or double) as a catalogued binary.
    eb_periods = ebs.dropna(subset=["period_d"]).groupby("tic")["period_d"].apply(list).to_dict()
    for i, row in fps[fps["label"].isna()].iterrows():
        for p in eb_periods.get(row["tic"], []):
            if any(abs(row["period_d"] / (p * r) - 1) < 0.01 for r in (0.5, 1, 2)):
                fps.loc[i, ["label", "source"]] = ["eclipse", "toi_fp_in_eb_catalogue"]
    fps["label"] = fps["label"].fillna("fp_unspecified")
    return fps


def relabel(table: pd.DataFrame, ebs: pd.DataFrame, comments: pd.DataFrame) -> pd.DataFrame:
    """Apply today's label rules to a table that is already built. Only false positives change."""
    table = table.copy()
    was_fp = table["source"].isin(["toi_fp", "toi_fp_comment", "toi_fp_in_eb_catalogue"])
    toi = table.loc[was_fp, "signal"].str.removeprefix("TOI-").astype(float)
    text = comments.drop_duplicates("toi").set_index("toi")["comment"]
    fps = table[was_fp].assign(comment=toi.map(text).fillna(""))
    table.loc[was_fp, ["label", "source"]] = label_false_positives(fps, _tidy_ebs(ebs))[["label", "source"]]
    return table


def build_labels(toi, ebs, comments, quiet_tics=(), max_per_class: int = 800) -> pd.DataFrame:
    """The full label table, one row per signal.

    `label` is one of config.CLASSES, or "fp_unspecified" for a false positive nobody has
    explained. Those are never trained on, but they are a fair test: the model should not
    call them planets. Quiet stars have no ephemeris, because their "dip" comes from our
    own search later.
    """
    t = _tidy_toi(toi).merge(comments, on="toi", how="left")
    e = _tidy_ebs(ebs)
    t["comment"] = t["comment"].fillna("")

    rows = []
    planets = t[t["disp"].isin(["CP", "KP"])]
    rows.append(planets.assign(label="transit", source="toi_" + planets["disp"].str.lower()))

    fps = label_false_positives(t[t["disp"] == "FP"], e)
    rows.append(fps)
    rows.append(t[t["disp"] == "FA"].assign(label="other", source="toi_fa"))

    # Binaries that are also TOIs are already handled above, or still undecided.
    rows.append(e[~e["tic"].isin(set(t["tic"]))].assign(label="eclipse", source="eb_catalogue"))
    known = _usable(pd.concat(rows, ignore_index=True)).drop_duplicates(["tic", "signal"])

    capped = [g.sample(min(len(g), max_per_class), random_state=SEED)
              for _, g in known.groupby("label")]
    in_catalogue = set(t["tic"]) | set(e["tic"])
    quiet = [q for q in quiet_tics if q not in in_catalogue]
    n_other = max_per_class - int((known["label"] == "other").sum())
    quiet = pd.Series(sorted(quiet), dtype="int64")
    quiet = quiet.sample(min(len(quiet), max(n_other, 0)), random_state=SEED)
    capped.append(pd.DataFrame({
        "tic": quiet, "signal": "quiet-" + quiet.astype(str), "period_d": np.nan,
        "t0_btjd": np.nan, "dur_d": np.nan, "label": "other", "source": "quiet_star",
    }))
    return pd.concat(capped, ignore_index=True).reindex(columns=LABEL_COLUMNS)
