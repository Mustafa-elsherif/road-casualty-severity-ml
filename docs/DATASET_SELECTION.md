# Dataset selection

How the project's dataset was chosen, and why the two strong alternatives were
rejected. Every row and column count below was **verified by downloading the
file and counting**, not taken from a dataset description page.

---

## 1. Requirements the dataset had to meet

| Requirement | Why it matters for CET341 |
|---|---|
| More than 50,000 real data rows | Set by the assignment; 100,000-500,000 preferred |
| At least ~12 meaningful columns | Needed for a substantial cleaning and preprocessing exercise |
| A clear real-world problem | The team has to explain *why* anyone cares |
| Genuine data-quality problems | A dataset that is already clean teaches nothing about cleaning |
| Every column explainable | Four students must be able to present the data dictionary |
| Supports all eight required chart types | Area, histogram, bar, pie, box, scatter, bubble, line |
| Supports a defensible ML task | For the optional modelling component |
| Open licence, verifiable source | Must be citable and reproducible |
| Downloadable without credentials | No Kaggle account or API key is available on the target machine |
| Processable on a normal laptop | Must run in Windows + VS Code with 8-16 GB RAM |

Trivial teaching datasets (Iris, Titanic) were excluded at the outset: both are
far below the row requirement and both are distributed pre-cleaned.

---

## 2. Candidates investigated

### Candidate A - DfT Road Safety Data (STATS19), Great Britain

| Property | Verified value |
|---|---|
| Source | <https://www.gov.uk/government/statistics/road-safety-data> |
| Publisher | Department for Transport, United Kingdom |
| Licence | Open Government Licence v3.0 |
| Files used | `collision`, `casualty`, `vehicle` CSVs for 2023, 2024, 2025 |
| Verified rows | **389,132 casualties**; 306,710 collisions; 557,277 vehicles |
| Verified columns | 24 (casualty) + 44 (collision) + 32 (vehicle) = 100 before selection |
| Columns after merging | 59 carried into the analysis dataset |
| Download size | 152.1 MB across 10 files |
| Authentication | None - public, direct HTTPS |
| Time period | 1 January 2023 - 31 December 2025 (1,096 distinct dates) |
| Documentation | Official code list covering **75 fields / 1,825 code definitions** |
| Latest release | 2025 data published September 2026 |

**The problem it poses.** Around 130,000 people a year are injured on British
roads. The police record every reported collision, but for administrative
purposes rather than analytical ones. Road-safety teams need to know which
circumstances turn a collision into a serious or fatal injury so that limited
resources prevent the most harm.

**Verified data-quality challenges.** These were confirmed by profiling the
actual files, not assumed:

- **Missingness is hidden, not absent.** `df.isna()` finds only 30 blank cells
  in 22.9 million. The real figure is **1,233,635 missing cells (5.37%)**,
  stored as the integer `-1` and as column-specific codes such as `9 = Unknown`.
  This single property makes the dataset an unusually good teaching case: a
  naive analysis of it is confidently wrong.
- **Everything is an integer code.** 48 columns are integer-coded categories, so
  the project must distinguish a category from a measurement before computing
  anything.
- **Dates and times are text.** `date` is `'DD/MM/YYYY'` and `time` is
  `'HH:MM'`, with the day-first ambiguity that implies.
- **Impossible values.** 2,182 engine capacities outside 50-10,000 cc.
- **Values that merely look impossible.** 6,611 "drivers" under 16 - of which
  5,059 are cyclists and 863 e-scooter riders, i.e. entirely valid. Only 547 are
  genuine errors. This forces the project to write a *vehicle-aware* rule rather
  than a blanket one.
- **A real extreme outlier.** One collision injured 142 people. Cross-checking
  against the casualty table confirmed it is genuine, not a typo.
- **A sentinel inside a text column.** `generic_make_model` is the literal
  string `'-1'` in 94,225 rows, and says `'... MODEL MISSING'` in 9,851 more.
- **High-cardinality text.** ~860 distinct make/model strings.
- **Severe per-column missingness.** `special_conditions_at_site` 49.4%,
  `age_of_vehicle` 49.2%, `junction_control` 46.1%.
- **Logical contradictions.** 711 rows where the casualty is both the driver and
  a car passenger.
- **Three tables requiring a verified join.** Genuine data-engineering work.
- **Class imbalance.** 21.7% KSI, and only 1.2% fatal.
- **Textbook target leakage.** `collision_severity` and the DfT's
  `*_adjusted_severity_*` columns are computed from the injury outcome. A
  student who leaves them in gets a near-perfect, worthless model.

**Chart suitability.** All eight types are meaningful: a 36-month time axis
(area, line), continuous age and engine capacity (histogram, box), ~20 road-user
categories (bar), three mutually exclusive road-user classes (pie), 353 local
authorities with two continuous measures (scatter), and an hour-of-day profile
with a volume dimension (bubble).

**ML suitability.** Predict KSI from circumstances known before the outcome.
Binary, imbalanced, with a real leakage trap to avoid.

---

### Candidate B - NYC TLC Yellow Taxi Trip Records

| Property | Verified value |
|---|---|
| Source | <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page> |
| Publisher | New York City Taxi & Limousine Commission |
| File checked | `yellow_tripdata_2024-01.parquet` (49.96 MB) |
| **Verified rows** | **2,964,624** (read from the Parquet metadata) |
| **Verified columns** | **19** |
| Authentication | None |
| Documentation | A short data dictionary PDF |

**Strengths.** Enormous, genuinely messy (negative fares, zero-passenger trips,
trips with impossible durations), and excellent for time-series work.

**Why it was not chosen.**

1. **Column meanings are thin.** Ten of the 19 columns are money amounts
   (`fare_amount`, `extra`, `mta_tax`, `tip_amount`, `tolls_amount`,
   `improvement_surcharge`, `congestion_surcharge`, `Airport_fee`,
   `total_amount`). The assignment requires students to explain what every
   column *means* and why it matters; eight surcharge fields do not give four
   students much to say, and the official dictionary is brief.
2. **Weak pie-chart and categorical story.** Almost every column is continuous
   or an opaque ID (`PULocationID` has 265 values with no meaning without a
   separate shapefile). Several of the eight required charts would have been
   contrived.
3. **No compelling supervised target.** Predicting fare or duration from
   distance is close to arithmetic, and `total_amount` is a deterministic sum of
   the other money columns - leakage so total that the exercise becomes trivial
   rather than instructive.
4. **Size is a liability, not an asset.** Nearly 3 million rows *per month*
   forces chunking and sampling that would consume project time without adding
   any cleaning insight.
5. **Thinner cleaning variety.** The defects are mostly numeric range problems.
   It has no coded-category standardisation, no mixed date formats, no
   high-cardinality text and no hidden sentinel codes.

---

### Candidate C - UCI Online Retail II

| Property | Verified value |
|---|---|
| Source | <https://archive.ics.uci.edu/dataset/502> |
| Publisher | UCI Machine Learning Repository (Dr Daqing Chen) |
| Licence | CC BY 4.0 |
| File checked | `online_retail_II.xlsx` (45.6 MB, inside a 45.6 MB zip) |
| **Verified rows** | **1,067,371** across two sheets (525,461 + 541,910) |
| **Verified columns** | **8** - `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country` |
| Authentication | None |

**Strengths.** Over a million rows, and a famously dirty dataset: cancelled
invoices with negative quantities, ~22% missing `Customer ID`, inconsistent
`Description` text, and test/adjustment stock codes mixed in with real products.

**Why it was not chosen.**

1. **Only 8 columns - it fails the column requirement.** This was the decisive
   factor. The assignment asks for roughly 12+ meaningful columns and a
   comprehensive data dictionary; eight columns, three of which are identifiers,
   cannot support one.
2. **No native supervised target.** The usual tasks (RFM segmentation, market
   basket analysis) are unsupervised. A classification target would have to be
   invented, which the brief explicitly warns against.
3. **Limited chart variety.** With one date, two numeric columns and one
   low-cardinality category (`Country`, dominated by the United Kingdom), a
   genuine bubble or box plot is hard to justify.
4. **Awkward format.** Two Excel sheets covering overlapping periods, loading
   slowly through `openpyxl`.

---

## 3. Weighted comparison

Scores are 1-10, judged against the evidence above, and weighted as the brief
specifies.

| Criterion | Weight | A: STATS19 | B: NYC Taxi | C: Online Retail II |
|---|---|---|---|---|
| Data-cleansing suitability | 25% | **10** | 6 | 8 |
| Problem clarity and interpretability | 20% | **10** | 7 | 7 |
| Size and computational practicality | 15% | **9** | 5 | 7 |
| Data-quality challenges | 15% | **10** | 7 | 8 |
| Dashboard potential | 10% | **9** | 6 | 5 |
| Machine Learning potential | 10% | **9** | 4 | 3 |
| Source reliability and reproducibility | 5% | **10** | 8 | 8 |
| **Weighted total** | **100%** | **9.65** | **6.10** | **7.00** |

<details><summary>Arithmetic</summary>

- **A:** 10(.25) + 10(.20) + 9(.15) + 10(.15) + 9(.10) + 9(.10) + 10(.05)
  = 2.50 + 2.00 + 1.35 + 1.50 + 0.90 + 0.90 + 0.50 = **9.65**
- **B:** 6(.25) + 7(.20) + 5(.15) + 7(.15) + 6(.10) + 4(.10) + 8(.05)
  = 1.50 + 1.40 + 0.75 + 1.05 + 0.60 + 0.40 + 0.40 = **6.10**
- **C:** 8(.25) + 7(.20) + 7(.15) + 8(.15) + 5(.10) + 3(.10) + 8(.05)
  = 2.00 + 1.40 + 1.05 + 1.20 + 0.50 + 0.30 + 0.40 = **7.00**

</details>

### Row requirement

| Candidate | Verified rows | Meets >50,000? |
|---|---|---|
| A - STATS19 (casualty level, 2023-2025) | 389,132 | Yes |
| B - NYC Yellow Taxi (Jan 2024) | 2,964,624 | Yes |
| C - Online Retail II | 1,067,371 | Yes |

All three pass on rows. Candidate C fails the **column** expectation with only
8, which is why it placed second rather than first despite being a well-known
data-cleaning dataset.

---

## 4. Decision

**Selected: Candidate A - DfT Road Safety Data (STATS19), 2023-2025, at
casualty level.**

Three reasons decided it.

1. **It is the best *cleaning* dataset of the three, which is what the module is
   about.** It contains, in one file, essentially every defect class the syllabus
   covers - hidden sentinel missingness, integer-coded categories, text dates,
   impossible values, a sentinel inside a text column, high-cardinality text,
   logical contradictions, class imbalance and target leakage. It also contains
   two traps that reward careful thinking rather than rule-following: negative
   longitudes that must *not* be treated as missing, and 6,000 under-16
   "drivers" who are mostly valid cyclists.

2. **The problem is immediately understandable and genuinely important.** Every
   student can explain why it matters whether a road casualty is killed or
   slightly injured, without needing any domain background. Neither taxi
   surcharges nor retail invoice lines carry that weight.

3. **The documentation is exceptional.** The DfT publishes an official code list
   defining 1,825 codes across 75 fields. That is what makes a *comprehensive*
   data dictionary achievable - the project cites the publisher's own
   definitions instead of guessing, and the two places where the official guide
   leaves a label blank are flagged as interpretations rather than quietly
   filled in.

**Practical confirmation.** 152 MB downloads in under a minute, the merged
dataset is 282 MB in memory, and the full pipeline including model training runs
in about nine minutes on the target Windows machine. No sampling is needed
anywhere, so every figure in the project is computed on the complete dataset.

### Known limitations accepted with this choice

- **Reported injury collisions only.** Damage-only collisions are absent, and
  unreported injury collisions - a large share of cycling injuries - are too. So
  the data describes *reported* road harm, not all road harm.
- **Police-recorded severity.** Severity is assessed at the scene, not
  medically, and the DfT publishes adjustment factors precisely because
  recording practice has changed between forces and over time.
- **Great Britain only.** Northern Ireland is published separately.
- **No exposure denominator.** The data counts casualties, not miles travelled,
  so it cannot by itself give a risk *rate* per journey.

These are documented in the report and the model card rather than glossed over.

---

## 5. Verification record

How the figures in this document were obtained, so they can be rechecked:

```powershell
# Row and column counts for the selected dataset
python scripts/download_data.py --verify     # prints verified rows per file
                                             # and writes data/raw/MANIFEST.json
```

| Claim | How it was verified |
|---|---|
| 389,132 casualty rows | Counted newlines in the three casualty CSVs, minus headers |
| 59 merged columns | `build_analysis_dataset().shape` |
| 1,825 code definitions | Row count of the extracted `data/interim/code_lookup.csv` |
| 1,233,635 true missing cells | `data_quality.sentinel_missing_report()` on the raw merge |
| 6,611 under-16 drivers; 5,059 cyclists | Cross-tab of `age_of_driver` against `vehicle_type` |
| 142-casualty collision is genuine | `data_validation.validate_casualty_count_consistency()`, 0 mismatches of 306,710 |
| NYC Taxi 2,964,624 x 19 | `pyarrow.parquet.ParquetFile(...).metadata` on the downloaded file |
| Online Retail II 1,067,371 x 8 | `openpyxl` sheet dimensions on the downloaded workbook |
| Licence: OGL v3.0 | Stated on the gov.uk dataset page |

The two rejected candidates were downloaded and measured during selection, then
deleted; they are not part of the repository.
