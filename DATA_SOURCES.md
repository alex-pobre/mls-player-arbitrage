# DATA_SOURCES.md

Source register for the MLS Player Arbitrage project.

**All access checks in this document were performed on 2026-08-26.** Every
coverage figure is *observed* — produced by `scripts/discovery/probe_sources.py`,
not estimated or recalled. Where a source could not be verified, it is marked
**UNVERIFIED** rather than described as if it worked.

Status legend:

| Status | Meaning |
| --- | --- |
| ✅ **PRIMARY** | Verified working, licensing acceptable, adopt as a core source |
| 🟡 **SECONDARY** | Verified working, but material coverage or licensing caveats |
| 🔵 **REFERENCE** | Useful for validation/context only, not a pipeline dependency |
| ❌ **REJECTED** | Investigated and ruled out; reason documented |

---

## Summary matrix

| # | Source | Data type | Coverage verified | Player ID | License / access | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | American Soccer Analysis API | Performance (xG, g+, xPass) | MLS 2013–2026 | Stable `player_id` | Free public API, no auth, rate limited | ✅ PRIMARY |
| 2 | American Soccer Analysis API | Salary (MLSPA-sourced) | MLS 2013–2026 | Same `player_id` | Same | ✅ PRIMARY |
| 3 | MLSPA Salary Guide | Salary (authoritative) | 2007–2026 | None (names only) | Public, union-published | 🟡 SECONDARY |
| 4 | `transfermarkt-datasets` (CC0) | Market value, transfers | MLS usable ~2020–2026 | TM numeric ID | CC0 1.0 on redistribution; upstream ToS conflict | 🟡 SECONDARY |
| 5 | Transfermarkt.com (direct) | Market value, transfers | n/a | n/a | ToS §11.1 forbids scraping **and AI/ML training** | ❌ REJECTED |
| 6 | FBref / Sports Reference | Performance | n/a | n/a | Cloudflare challenge; HTTP 403 | ❌ REJECTED |
| 7 | StatsBomb Open Data | Event-level | MLS **2023 only** | SB ID | StatsBomb open-data licence | 🔵 REFERENCE |
| 8 | Understat | Performance | No MLS coverage | — | — | ❌ REJECTED |
| 9 | MLS unofficial stats APIs | Roster / match | Endpoints 404 | — | Undocumented | ❌ REJECTED |
| 10 | MLS Club Roster Profiles | DP / U22 / TAM flags | 2025, 2026 published | None | Public web/PDF | 🟡 SECONDARY |

---

## 1–2. American Soccer Analysis (ASA) public API ✅ PRIMARY

- **Source name:** American Soccer Analysis
- **URL:** `https://app.americansocceranalysis.com/api/v1/` — OpenAPI spec at
  `https://app.americansocceranalysis.com/api/v1/openapi.json`
- **Site:** https://www.americansocceranalysis.com
- **Data type:** Season-aggregated and match-level player/team performance
  models, plus MLSPA-sourced salary records.
- **Coverage (observed):** 128 endpoints across 7 leagues (`mls`, `mlsnp`,
  `nasl`, `nwsl`, `usl1`, `uslc`, `usls`). MLS is the deepest.
- **Historical depth (observed):** 2013–2026 for player xGoals, Goals Added and
  salaries. 2011 and 2012 return zero rows — **2013 is the true floor.**
- **Update frequency:** Continuous during the season (2026 already returns 797
  players as of 2026-08-26).
- **Player identifier:** Stable opaque `player_id` (e.g. `0Oq60APM6D`), shared
  across *all* MLS endpoints including salaries. This is the single most
  valuable property of this source.

### Endpoints adopted

| Endpoint | Key fields |
| --- | --- |
| `/mls/players` | `player_id`, `birth_date`, `height_ft/in`, `weight_lb`, `nationality`, `primary_general_position`, `season_name[]` |
| `/mls/players/xgoals` | `minutes_played`, `shots`, `shots_on_target`, `goals`, `xgoals`, `xplace`, `key_passes`, `primary_assists`, `xassists`, `points_added`, `xpoints_added` |
| `/mls/players/goals-added` | Per-action-type `goals_added_raw`, `goals_added_above_avg`, `count_actions` for Dribbling, Fouling, Interrupting, Passing, Receiving, Shooting |
| `/mls/players/xpass` | `attempted_passes`, `pass_completion_percentage`, `xpass_completion_percentage`, `passes_completed_over_expected`, `avg_distance_yds`, `avg_vertical_distance_yds`, `share_team_touches`, `count_games` |
| `/mls/goalkeepers/xgoals`, `/mls/goalkeepers/goals-added` | Separate GK model — satisfies the brief's requirement for a distinct goalkeeper feature set |
| `/mls/players/salaries` | `base_salary`, `guaranteed_compensation`, `position`, `team_id`, **`mlspa_release`** |
| `/mls/teams/xgoals`, `/mls/teams/xpass`, `/mls/teams/goals-added` | Team-strength / context inputs |
| `/mls/games`, `/mls/games/shots` | Match and shot level, for player-date granularity if needed |

### Why this is the project spine

Performance and salary share `player_id`, so they join with **no entity
resolution at all**. Observed join rate between salary records and players with
≥500 minutes:

| Season | Players ≥500 min | Joined to a salary record | Join rate |
| --- | --- | --- | --- |
| 2013 | 375 | 375 | 100% |
| 2015 | 399 | 395 | 99% |
| 2018 | 442 | 442 | 100% |
| 2021 | 558 | 558 | 100% |
| 2023 | 602 | 601 | 100% |
| 2025 | 622 | 620 | 100% |
| 2026 (partial) | 503 | 493 | 98% |

### `mlspa_release`: the reason salary is usable for temporal modelling

Each salary row carries the MLSPA publication date it came from. Observed
release dates:

| Season | Releases |
| --- | --- |
| 2013 | 05-01, 08-01, 09-15 |
| 2015 | 07-15, 09-15 |
| 2019 | 06-01, 09-13 |
| 2020 | **12-01 only** (COVID-shortened season) |
| 2023 | 04-30, 09-15 |
| 2025 | 05-23, 10-01 |
| 2026 | 04-16 (to date) |

This gives an explicit observation date for every compensation figure, which is
what makes a point-in-time (as-of) join possible. Without it, salary would be an
undated annual attribute and a standing leakage hazard.

### Known limitations

- **10,000-row response cap.** An unfiltered `/mls/players/salaries` call
  returns exactly 10,000 rows and silently truncates: 2013 shows 901 rows in the
  unfiltered pull but 1,697 when queried alone. **All ingestion must paginate by
  season.** This is a silent-corruption trap, not a rate limit.
- No non-penalty xG field is exposed; penalties are not separable from `xgoals`.
- Defensive output is expressed only through Goals Added `Interrupting`, not raw
  tackles/interceptions/blocks.
- `season_name[]` on `/mls/players` lists a player's **entire** career including
  future seasons relative to any historical prediction date — a leakage vector.
- `goals_added_above_avg` is centred on the completed season's league average,
  so it is a season-complete statistic (fine at an offseason prediction date,
  not fine mid-season).

### Licensing / redistribution

No formal terms-of-use page was located (`/api` and
`/american-soccer-analysis-api` both return HTTP 404). ASA publishes and
maintains official client libraries — `itscalledsoccer` on
[PyPI](https://pypi.org/project/itscalledsoccer/) (v2.1.0, MIT, requires Python
≥3.10) and [CRAN](https://cran.r-project.org/web/packages/itscalledsoccer/) —
which is a clear signal that programmatic access is sanctioned. Documentation
states rate limiting is enabled and the client batches large queries.

**Adopted posture:** treat as free-to-use with attribution; cache locally;
query one season at a time with backoff; **do not commit or redistribute bulk
raw ASA responses** (`data/raw/` is gitignored). Credit American Soccer Analysis
prominently in README, dashboard and model card.

---

## 3. MLSPA Salary Guide 🟡 SECONDARY

- **URL:** https://mlsplayers.org/resources/salary-guide
- **Data type:** Authoritative player compensation, published by the players' union.
- **Coverage (observed):** 2007–2026, released ~2× per year.
- **Formats (observed):** PDF for 2007–2023; CSV appears only for the 2024 Fall,
  2025 October and 2026 Spring releases.
- **Fields (verified, 2026 Spring CSV, 915 rows):**
  `First Name, Last Name, Club Name, Position, PA Base Salary, CY Guaranteed Comp (PA)`
- **Player identifier:** **None.** Names only — no DOB, no ID.
- **Filename pattern:** irregular and non-derivable. Observed examples:
  - `s3.amazonaws.com/mlspa/Spring-2026-MLSPA-Salary-Guide.csv`
  - `s3.amazonaws.com/mlspa/MLS-Salary-List-10-2025-REVISED.csv`
  - `s3.amazonaws.com/mlspa/Salary-Release-FALL-2024_241024_164547.csv`
  - `s3.amazonaws.com/mlspa/September-15-2015-Salary-Information-Alphabetical.pdf`

### Role in this project

**Not the primary salary path.** ASA already delivers MLSPA figures joined to a
stable `player_id` for 2013–2026, which removes both the PDF-parsing problem and
a name-matching problem that has no DOB to disambiguate it.

MLSPA raw files are used instead as an **independent verification sample**: for
2–3 seasons, parse the raw guide and reconcile against ASA salaries to confirm
ASA has not silently transformed, averaged or mis-attributed compensation.

### Manual acquisition

Files are placed in `data/raw/mlspa/` using their original filenames. Required
filenames and expected row counts will be recorded in the Phase 2 data
dictionary. No scraping loop is built for this source — the filenames are
irregular enough that a scraper would be brittle, which the brief explicitly
warns against.

### Limitations

- No roster designation (DP / U22 / Homegrown / TAM) in any release.
- Contains only players under contract at the release date — players who left
  mid-season are absent from the following release.
- The 2020 season has a single December release.

---

## 4. `transfermarkt-datasets` (CC0 redistribution) 🟡 SECONDARY

- **Source:** https://github.com/dcaribou/transfermarkt-datasets
- **Bulk CSV host:** `https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/*.csv.gz`
- **Also published to:** [Kaggle `davidcariboo/player-scores`](https://www.kaggle.com/datasets/davidcariboo/player-scores), and a single-file DuckDB build.
- **License:** CC0 1.0 Universal (verified in the repository `LICENSE` file).
- **Update frequency:** Weekly, per the repository README and CI badges.
- **Data type:** Market valuations, transfers, player biography, appearances.

### Verified MLS inclusion

MLS is present as competition `MLS1` (30 clubs, 858 players, total value
€1.40bn in the competitions snapshot). Liga MX is also covered, which matters
for MLS → Liga MX transfer destinations.

### Tables and volumes (observed)

| Table | Rows | Notes |
| --- | --- | --- |
| `competitions` | 65 | MLS1 confirmed present |
| `clubs` | 796 | **Current** snapshot; 30 MLS clubs; each club carries only its *present* league |
| `players` | 50,149 | `date_of_birth`, `country_of_citizenship`, `sub_position`, `foot`, `height_in_cm`, `contract_expiration_date`, `international_caps`, `agent_name` |
| `player_valuations` | 656,301 | `player_id`, `date`, `market_value_in_eur`, club + competition at valuation |
| `transfers` | 175,165 | `transfer_date`, `transfer_season`, from/to club, `transfer_fee`, `market_value_in_eur` |
| `appearances` | ~1.8M | Not adopted — ASA covers MLS performance better |

### Coverage of MLS players — the binding constraint on this project

Unique players holding a market valuation **while at an MLS club**, against the
ASA population of players with ≥500 minutes that season:

| Season | Players valued (TM) | ASA ≥500 min | Ratio |
| --- | --- | --- | --- |
| 2015 | 54 | 399 | 14% |
| 2016 | 91 | 381 | 24% |
| 2017 | 136 | 432 | 31% |
| 2018 | 180 | 442 | 41% |
| 2019 | 225 | 470 | 48% |
| 2020 | 330 | 466 | 71% |
| 2021 | 399 | 558 | 71% |
| 2022 | 457 | 552 | 83% |
| 2023 | 555 | 602 | 92% |
| 2024 | 622 | 591 | >100% |
| 2025 | 745 | 622 | >100% |
| 2026 | 806 | 503 | >100% |

Ratios exceed 100% from 2024 because Transfermarkt also values squad players
below the 500-minute cut. **Market-value coverage is thin before 2020 and
usable from roughly 2022 onward.** See DISCOVERY.md §5 for what this does to the
feasible modelling window.

### Valuation timing

Transfermarkt revalues in large batches roughly twice a year, not continuously:

| Season | Distinct dates | Largest batches |
| --- | --- | --- |
| 2019 | 44 | 2019-11-30 (188), 2019-05-27 (181) |
| 2023 | 20 | 2023-08-22 (536), 2023-12-18 (517) |
| 2025 | 10 | 2025-12-11 (696), 2025-06-05 (658) |

Market value is therefore a **step function observed ~2× per year**, and it
aligns reasonably well with the MLSPA release cadence.

### Transfer fee coverage

Outbound moves from MLS clubs, 2015-01-01 onward:

| Encoding | Count |
| --- | --- |
| Fee > 0 | 369 |
| Fee = 0 | 1,039 |
| Fee empty | 187 |

Fee distribution where > 0: median €675,000, p90 €6.0m, max €29.5m.

| Threshold | Moves at or above |
| --- | --- |
| €1m | 156 |
| €3m | 80 |
| €5m | 47 |
| €10m | 18 |

**There is no `transfer_type` column.** A zero fee conflates free transfer, loan,
out-of-contract departure, and undisclosed fee. This materially damages the
two-stage hurdle model described in the brief §18 — see DISCOVERY.md §8.

### Data-quality hazards (observed)

- **492 transfer rows are dated after 2026-08-26**, 385 of them on `2026-12-31`.
  These are contract-end placeholders, not transfer events. Naive ingestion
  would fabricate phantom transfers and inject future information.
- `clubs.csv` is a present-day snapshot: it lists each club's *current* league,
  so it cannot be used to determine which league a club was in historically.
  Chivas USA (folded 2014) is absent.
- `players.csv` fields `market_value_in_eur`, `highest_market_value_in_eur`,
  `international_caps`, `contract_expiration_date`, `current_club_id` are
  **as-of-today snapshots** and are banned as model features (see
  DISCOVERY.md §7).
- **Survivorship pruning.** `players.csv` is heavily weighted toward current
  players: 22,292 rows have `last_season` = 2025 versus ~1,600–2,000 per year
  for 2012–2023. Prominent former MLS players — Matt Besler, Jeff Larentowicz,
  Darlington Nagbe, Axel Sjöberg — return **zero** rows. Their pages exist on
  transfermarkt.com; they have been dropped from this redistribution.

### Licensing position — read this carefully

The redistribution is CC0. The **upstream** source is not. Transfermarkt's terms
of use §11.1 states:

> "The User is not permitted to access or copy the Digital Content using bots,
> spiders, screen scraping or other automated processes. The user is also
> prohibited from using the digital content for the training or development of
> artificial intelligence (AI)..."

That clause prohibits both the collection method and, on a plain reading, the
downstream modelling use. A CC0 declaration by a third party does not extinguish
the upstream rights position.

**Adopted posture:**

1. **Never scrape transfermarkt.com directly** from this project.
2. Use only the CC0 redistribution, cite it, and state the upstream conflict
   openly in README, METHODOLOGY.md and MODEL_CARD.md rather than concealing it.
3. **Architect the Transfermarkt layer as optional.** The pipeline must build,
   run, validate and produce useful output with this layer disabled. This is
   both a licensing hedge and good engineering — see DISCOVERY.md §3.

This is a judgement call with real downside either way, and it is flagged for
decision at the Phase 1 gate rather than settled unilaterally.

---

## 5. Transfermarkt.com (direct scraping) ❌ REJECTED

Rejected on terms of use §11.1 (quoted above). Not attempted.

---

## 6. FBref / Sports Reference ❌ REJECTED

- **URL:** https://fbref.com/en/comps/22/Major-League-Soccer-Stats
- **Verified 2026-08-26:** the MLS stats page returns **HTTP 403**, and even
  `/robots.txt` returns a Cloudflare interactive JavaScript challenge rather
  than a robots file.

Programmatic access is not available without solving a bot challenge, which is
circumvention rather than access. FBref would otherwise have been attractive
(progressive passes/carries, pressures, aerials). **Rejected as a pipeline
dependency.** The analytical capability lost is documented in DISCOVERY.md §6;
ASA Goals Added covers much of the same ground through a different lens.

---

## 7. StatsBomb Open Data 🔵 REFERENCE

- **URL:** https://github.com/statsbomb/open-data
- **MLS coverage (verified):** **`Major League Soccer, 2023` only**
  (`competition_id` 44, `season_id` 107). One season.
- Also carries `North American League, 1977` — historical NASL, not useful here.
- **License:** StatsBomb open-data licence (`LICENSE.pdf`, retrieved
  successfully), requires attribution and restricts commercial use.

A single season cannot support a longitudinal player-season panel. Retained as
an optional **validation** asset: event-level 2023 data could be used to sanity
check ASA-derived metrics for that one season. Not a pipeline dependency.

---

## 8. Understat ❌ REJECTED

Understat covers the top five European leagues only. No MLS coverage. The brief
listed it "where applicable" — it is not applicable.

---

## 9. MLS unofficial stats APIs ❌ REJECTED

Endpoints commonly cited in the community were probed on 2026-08-26 and all
returned **HTTP 404**:

- `https://sportapi.mlssoccer.com/api/players?culture=en-us`
- `https://stats-api.mlssoccer.com/v1/players?season_opta_id=2024`
- `https://sportapi.mlssoccer.com/api/matches?culture=en-us&competition=98`

These are undocumented, unversioned and evidently unstable. Not adopted. They
are recorded here so the question is not re-investigated later.

---

## 10. MLS Club Roster Profiles (DP / U22 / TAM) 🟡 SECONDARY — PARTIAL

- **URL:** https://www.mlssoccer.com/about/roster-rules-and-regulations and the
  annual "Club Roster Profiles" releases (2025 and 2026 editions located).
- MLS publishes roster-designation snapshots denoting Designated Players, U22
  Initiative players and TAM players.

**Gap:** only recent seasons appear to be published in this form. Designation
history for 2015–2023 is not available as a structured dataset from any source
located in this phase.

**Consequence:** DP / U22 / Homegrown status — genuinely important MLS
roster economics, and explicitly requested in the brief §16 — cannot be
populated reliably across the historical panel. The brief also says *"Do not
invent contract fields."* Options are set out in DISCOVERY.md §6 (data gaps);
the recommended path is a **derived, clearly-labelled DP proxy from the salary
distribution** rather than a fabricated designation field, with true designation
used only where it can be sourced.

---

## Sources

- [American Soccer Analysis](https://www.americansocceranalysis.com/) — [API spec](https://app.americansocceranalysis.com/api/v1/openapi.json), [itscalledsoccer (PyPI)](https://pypi.org/project/itscalledsoccer/), [itscalledsoccer (CRAN)](https://cran.r-project.org/web/packages/itscalledsoccer/itscalledsoccer.pdf)
- [MLS Players Association Salary Guide](https://mlsplayers.org/resources/salary-guide)
- [transfermarkt-datasets (dcaribou)](https://github.com/dcaribou/transfermarkt-datasets) — [Kaggle mirror](https://www.kaggle.com/datasets/davidcariboo/player-scores)
- [Transfermarkt terms of use](https://www.transfermarkt.us/intern/anb)
- [FBref MLS](https://fbref.com/en/comps/22/Major-League-Soccer-Stats)
- [StatsBomb Open Data](https://github.com/statsbomb/open-data)
- [MLS Roster Rules and Regulations](https://www.mlssoccer.com/about/roster-rules-and-regulations)
