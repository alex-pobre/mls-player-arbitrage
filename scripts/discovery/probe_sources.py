"""
Phase 1 (Discovery) source probe.

Regenerates every empirical number quoted in DISCOVERY.md and DATA_SOURCES.md.
This is *reconnaissance*, not pipeline code -- it writes nothing to data/ and
builds no features. Phase 2 replaces it with real ingestion modules.

Usage:
    python scripts/discovery/probe_sources.py --workdir <scratch dir>

Requires network access. Downloads ~17 MB (gzipped Transfermarkt CSVs) plus
~30 small ASA API responses, cached in --workdir so reruns are cheap. Run time
is dominated by the ASA API, which is rate limited; the script deliberately
queries one season at a time.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import math
import re
import statistics
import unicodedata
import urllib.request
from pathlib import Path

ASA = "https://app.americansocceranalysis.com/api/v1/mls"
TM = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"

SEASONS = range(2013, 2027)
MODEL_SEASONS = range(2015, 2026)  # 2026 excluded: season still in progress
MIN_MINUTES = 500
TODAY = "2026-08-26"  # date the discovery numbers were captured


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "mls-arbitrage-discovery/0.1"})
        with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as fh:
            fh.write(r.read())
    return dest


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def load_gz_csv(p: Path):
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def norm_name(s: str) -> str:
    """Accent-strip, lowercase, drop punctuation.

    Deliberately simple: the point is to measure how far a *transparent* rule
    gets us, not to maximise the match count.
    """
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z ]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def probe_asa_coverage(w: Path):
    section("ASA COVERAGE AND INTERNAL JOIN RATE (performance <-> salary)")
    xg, sal = {}, {}
    for y in SEASONS:
        xg[y] = load_json(fetch(ASA + "/players/xgoals?season_name=" + str(y), w / ("asa_xg_%d.json" % y)))
        sal[y] = load_json(fetch(ASA + "/players/salaries?season_name=" + str(y), w / ("asa_sal_%d.json" % y)))

    print("%-8s%8s%8s%10s%13s%8s%7s" % ("season", "xgoals", ">=500m", "sal rows", "sal players", "joined", "join%"))
    for y in SEASONS:
        pop = set(r["player_id"] for r in xg[y] if (r.get("minutes_played") or 0) >= MIN_MINUTES)
        sp = set(r["player_id"] for r in sal[y])
        j = len(pop & sp)
        pct = 100.0 * j / len(pop) if pop else 0.0
        print("%-8d%8d%8d%10d%13d%8d%6.0f%%" % (y, len(xg[y]), len(pop), len(sal[y]), len(sp), j, pct))
    return xg, sal


def probe_salary_collinearity(sal: dict) -> None:
    section("MONETARY COLLINEARITY: base_salary vs guaranteed_compensation")

    def corr(a, b):
        ma, mb = statistics.mean(a), statistics.mean(b)
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
        return num / den if den else float("nan")

    def spearman(a, b):
        def rank(v):
            order = sorted(range(len(v)), key=lambda i: v[i])
            r = [0] * len(v)
            for pos, i in enumerate(order):
                r[i] = pos
            return r
        return corr(rank(a), rank(b))

    print("%-8s%6s%10s%13s%10s%9s" % ("season", "n", "pearson", "pearson_log", "spearman", "gc>base"))
    for y in MODEL_SEASONS:
        latest = {}
        for r in sal[y]:  # keep the final release of each season
            k = r["player_id"]
            if k not in latest or (r.get("mlspa_release") or "") > (latest[k].get("mlspa_release") or ""):
                latest[k] = r
        rows = [r for r in latest.values() if r.get("base_salary") and r.get("guaranteed_compensation")]
        b = [float(r["base_salary"]) for r in rows]
        g = [float(r["guaranteed_compensation"]) for r in rows]
        lb = [math.log1p(x) for x in b]
        lg = [math.log1p(x) for x in g]
        prem = 100.0 * sum(1 for x, y2 in zip(b, g) if y2 > x * 1.001) / len(rows)
        print("%-8d%6d%10.4f%13.4f%10.4f%8.0f%%" % (y, len(rows), corr(b, g), corr(lb, lg), spearman(b, g), prem))


def probe_transfermarkt(w: Path):
    section("TRANSFERMARKT (CC0 REDISTRIBUTION) -- MLS COVERAGE")
    tables = {}
    for name in ("competitions", "clubs", "players", "player_valuations", "transfers"):
        tables[name] = load_gz_csv(fetch(TM + "/" + name + ".csv.gz", w / (name + ".csv.gz")))
        print("  %-20s %8d rows" % (name, len(tables[name])))

    pv = tables["player_valuations"]
    pl = tables["players"]
    tr = tables["transfers"]
    cl = tables["clubs"]

    print("\n-- market-value observations on players AT an MLS club --")
    mls_pv = [r for r in pv if r["player_club_domestic_competition_id"] == "MLS1"]
    by_year = collections.defaultdict(set)
    for r in mls_pv:
        by_year[r["date"][:4]].add(r["player_id"])
    print("%-8s%16s" % ("year", "players valued"))
    for y in sorted(by_year):
        if y >= "2015":
            print("%-8s%16d" % (y, len(by_year[y])))

    print("\n-- valuation date clustering (how often TM revalues) --")
    for y in ("2019", "2023", "2025"):
        d = collections.Counter(r["date"] for r in mls_pv if r["date"][:4] == y)
        print("  %s: %d distinct dates; largest batches %s" % (y, len(d), d.most_common(3)))

    print("\n-- outbound transfer fees from MLS clubs --")
    mls_clubs = set(c["club_id"] for c in cl if c["domestic_competition_id"] == "MLS1")
    print("  MLS clubs present in clubs.csv: %d (current snapshot, not historical)" % len(mls_clubs))
    out = [r for r in tr if r["from_club_id"] in mls_clubs and r["transfer_date"][:4] >= "2015"]
    enc = collections.Counter()
    for r in out:
        v = r["transfer_fee"]
        enc["EMPTY" if v == "" else ("ZERO" if float(v) == 0 else "POSITIVE")] += 1
    print("  fee encoding 2015+: %s" % dict(enc))
    fees = sorted(float(r["transfer_fee"]) for r in out if r["transfer_fee"] and float(r["transfer_fee"]) > 0)
    if fees:
        def pctl(p):
            return fees[min(len(fees) - 1, int(p / 100.0 * len(fees)))]
        print("  fee>0 n={}  median EUR {:,.0f}  p90 EUR {:,.0f}  max EUR {:,.0f}".format(
            len(fees), pctl(50), pctl(90), fees[-1]))
        for th in (1e6, 3e6, 5e6, 1e7):
            print("    moves with fee >= EUR {:>12,.0f}: {:4d}".format(th, sum(1 for f in fees if f >= th)))

    print("\n-- date-quality hazard: future-dated transfer rows --")
    fut = [r for r in tr if r["transfer_date"] > TODAY]
    print("  rows dated after %s: %d" % (TODAY, len(fut)))
    print("  most common such dates: %s" % collections.Counter(r["transfer_date"] for r in fut).most_common(3))
    return pv, pl, tr, cl


def probe_entity_resolution(w: Path, xg: dict, pl: list) -> None:
    section("ENTITY RESOLUTION FEASIBILITY: ASA -> TRANSFERMARKT")
    asa_pl = {r["player_id"]: r for r in load_json(fetch(ASA + "/players", w / "asa_players.json"))}

    pop = collections.defaultdict(set)
    for y in MODEL_SEASONS:
        for r in xg[y]:
            if (r.get("minutes_played") or 0) >= MIN_MINUTES:
                pop[r["player_id"]].add(y)
    print("modelling population (>=%d min in >=1 season, %d-%d): %d"
          % (MIN_MINUTES, min(MODEL_SEASONS), max(MODEL_SEASONS), len(pop)))
    have_dob = sum(1 for p in pop if (asa_pl.get(p) or {}).get("birth_date"))
    print("  ASA birth_date present: %d/%d = %.1f%%" % (have_dob, len(pop), 100.0 * have_dob / len(pop)))

    tm_dob = collections.defaultdict(list)
    for r in pl:
        d = r["date_of_birth"][:10]
        if d:
            tm_dob[d].append(r)

    tiers = collections.Counter()
    unmatched_by_last_season = collections.Counter()
    for pid, yrs in pop.items():
        a = asa_pl.get(pid)
        if not a:
            tiers["no ASA profile"] += 1
            continue
        n = norm_name(a.get("player_name"))
        d = (a.get("birth_date") or "")[:10]
        cands = tm_dob.get(d, [])
        if not cands:
            tiers["DOB absent from TM entirely"] += 1
            unmatched_by_last_season[max(yrs)] += 1
            continue
        if len([r for r in cands if norm_name(r["name"]) == n]) == 1:
            tiers["T1 exact name+DOB"] += 1
            continue
        toks = set(n.split())
        hit = [r for r in cands if toks & set(t for t in norm_name(r["name"]).split() if len(t) >= 4)]
        if len(hit) == 1:
            tiers["T2 DOB + shared name token"] += 1
        elif len(hit) > 1:
            tiers["T3 DOB + ambiguous token (manual review)"] += 1
        else:
            tiers["T4 DOB collision, no name overlap (treat as no match)"] += 1
            unmatched_by_last_season[max(yrs)] += 1

    n = len(pop)
    for k, v in tiers.most_common():
        print("  %-52s %5d  %5.1f%%" % (k, v, 100.0 * v / n))
    auto = tiers["T1 exact name+DOB"] + tiers["T2 DOB + shared name token"]
    print("\n  ==> auto-resolvable (T1+T2): %d/%d = %.1f%%" % (auto, n, 100.0 * auto / n))

    print("\n-- unmatched players by LAST qualifying season (survivorship check) --")
    for y in sorted(unmatched_by_last_season):
        print("   %d: %d" % (y, unmatched_by_last_season[y]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True, help="scratch dir for cached probe downloads")
    a = ap.parse_args()
    w = Path(a.workdir)
    w.mkdir(parents=True, exist_ok=True)

    xg, sal = probe_asa_coverage(w)
    probe_salary_collinearity(sal)
    _pv, pl, _tr, _cl = probe_transfermarkt(w)
    probe_entity_resolution(w, xg, pl)
    section("DONE -- the numbers above are the evidence base for DISCOVERY.md")


if __name__ == "__main__":
    main()
