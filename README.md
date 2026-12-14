# madrid-congestion

Advanced project - RUC

Early warning of persistent high occupancy in Madrid's districts, from the City Council's open
loop-detector data (2022-2024). The data give traffic flow and occupancy but no independent measure of
congestion. The event predicted is therefore the onset of **persistent high occupancy**: at least two
consecutive 15-minute slots at or above the district's 2022 95th-percentile occupancy. Three warning
approaches are compared 30 and 60 minutes ahead: forecasting flow, forecasting occupancy, and
classifying the onset directly. Each approach uses the same inputs and is built with a linear model and
with XGBoost. SARIMA is a separate classical benchmark.

The years have fixed roles. 2022 fits every model, rule and reference. 2023 tunes XGBoost and sets every
warning threshold. 2024 is the test year. The design was frozen on 29 October 2026, and the 2024 test was
run once, on 10 November 2026 (notebook 4.0).

## Contents

```
madrid-congestion/
├── README.md
├── pyproject.toml, uv.lock     <- Dependencies, pinned (uv, Python 3.12)
├── madrid_congestion/          <- The package: data pipeline, labels, features, models, evaluation
│   ├── config.py               <- Paths, data sources, and every data and label rule as a constant
│   ├── dataset.py              <- Commands: download the monthly files and convert them to Parquet
│   ├── districts.py            <- Commands: fixed sensor panel and district series
│   ├── labels.py               <- High-occupancy threshold, onsets, calm origins, targets
│   ├── features.py             <- Model inputs at each forecast origin
│   ├── models.py               <- Linear models, XGBoost and the 30-trial search
│   ├── sarima.py               <- SARIMA benchmark
│   ├── evaluation.py           <- AP, warning thresholds, POD, FAR and CSI
│   ├── bootstrap.py            <- Paired week-block bootstrap
│   ├── frozen.py               <- Frozen design: saves, checks and reloads every 2022/2023 choice
│   └── plots.py                <- Shared style for the report figures
├── tests/                      <- pytest tests for the package
├── notebooks/                  <- The analysis, numbered in the order it was run
├── models/                     <- Frozen 2022/2023 choices, read by the 2024 test
├── reports/
│   ├── figures/                <- Figures used in the paper
│   └── notebook-pdfs/          <- Every notebook as a PDF, with its saved outputs
└── data/                       <- Only the derived files the later notebooks need (see below)
    ├── external/               <- Sensor location snapshots, December 2021 and December 2022
    ├── processed/              <- Fixed sensor panel and the district series 2022, 2023 and 2024
    └── interim/                <- Saved warning scores (scores-*.parquet)
```

The raw monthly files (about 2.7 GB) are not included. The commands under *Full rebuild* download them
from the source.

## Reading the results without running anything

Every notebook was saved with its outputs. `reports/notebook-pdfs/` holds the same notebooks as PDFs,
so the whole analysis, including the 2024 test (`4.0-anh-final-test-2024.pdf`), can be read without
installing anything.

## Setup

Requirements: [uv](https://docs.astral.sh/uv/) and an internet connection for the first install. uv
installs Python 3.12 and the exact package versions in `uv.lock`. The commands are the same on
Windows, Linux and macOS, and are run from the `madrid-congestion` folder.

```
uv sync          # creates .venv with Python 3.12 and every dependency
uv run pytest    # runs the package tests
```

To run a notebook, open it in VS Code and choose the `.venv` interpreter as its kernel. Or start
Jupyter with `uv run --with jupyter jupyter lab`. Each notebook is run with *Restart and Run All*.

## The notebooks

| Notebook | What it does | Needs the raw data | Writes |
|---|---|---|---|
| 1.0 data quality | Derives the data rules (sensor panel, minimum samples, flow limit, valid slot), 2022-2023 | Yes | Figures 3.2-3.4 |
| 2.0 label construction | Builds and checks the persistent high-occupancy label on 2022 | Yes | Figures 2.1, 3.1, 3.5 and 3.7 |
| 2.1 superseded label check | Reproduces why the original, curve-based label was dropped. Not part of the final pipeline | Yes | Nothing |
| 3.0 warning MVP | Linear models and the two baselines | No | `models/design.json`, 2022 references and calendar, `scores-linear` |
| 3.1 XGBoost | Tunes and fits the three XGBoost approaches | No | `models/xgboost-selected.json`, `scores-xgboost` |
| 3.2 flow ablation | The direct classifier with and without flow | No | `models/xgboost-ablation.json`, `scores-ablation` |
| 3.3 SARIMA | The classical benchmark | No | `models/sarima-2022.json`, `scores-sarima` |
| 3.4 threshold calibration | Sets every warning threshold on 2023 | No | `models/thresholds-2023.json` |
| 3.5 bootstrap 2023 | Implementation check of the bootstrap on 2023 | No | Nothing |
| 3.6 final-path rehearsal | Runs the whole 2024 path on 2023 and checks it reproduces the frozen values | No | Nothing |
| 4.0 final test 2024 | The single test on 2024 | No | `scores-2024` |

Figures 2.2 and 3.6 of the paper are explanatory drawings with invented values. They contain no data
and no notebook writes them.

**What can be run with the included files.** Notebooks 3.0 to 4.0 run on the files in `data/`, without
the download. Notebooks 1.0, 2.0 and 2.1 read the monthly readings and need the full rebuild below.

**Read this before rerunning 3.0 to 3.4.** These notebooks write the frozen files in `models/`, so a rerun
replaces the files the 2024 test was run with. To check the frozen design and the test path without
touching them, run 3.6. Notebook 4.0 refits the models from the frozen settings and chooses nothing itself. A rerun
of 4.0 rewrites `data/interim/scores-2024.parquet`. The original run of 10 November 2026 is the one
saved in the notebook and its PDF.

## Full rebuild from the source data

The data come from the Madrid City Council open data portal: dataset 208627 (*Histórico de datos del
tráfico*) for the monthly readings and dataset 202468 for the sensor locations, both on
[datos.madrid.es](https://datos.madrid.es).

```
uv run python -m madrid_congestion.dataset download             # 36 monthly zips, about 2.7 GB, into data/raw/
uv run python -m madrid_congestion.dataset convert              # one Parquet file per month, into data/interim/
uv run python -m madrid_congestion.dataset download-locations   # two location files, into data/external/
uv run python -m madrid_congestion.districts build-panel        # fixed sensor panel chosen on 2022
uv run python -m madrid_congestion.districts build-district-series   # district series 2022 and 2023
```

`build-panel` should report c = 0.66 and 2,865 sensors in 20 districts. Then run notebooks 1.0 to 3.6
in order.

The 2024 district series is locked by the code. It can only be built with the test-run option, which first
checks that every frozen file in `models/` is present and unchanged:

```
uv run python -m madrid_congestion.districts build-district-series 2024 --test-run
```

Then run notebook 4.0.

## Main rules

The rules are constants in `madrid_congestion/config.py`. The paper explains each one.

- **Data.** Urban sensors only, and clock-change rows removed. A valid reading has 15 one-minute samples,
  flow and occupancy present, and flow at most 5,000 vehicles per hour. District values are means over
  a fixed sensor panel chosen on 2022. A district slot is valid if at least 30 panel sensors and at least
  half of the panel report. Invalid slots are never filled in.
- **Label.** A district is studied if at least half of its 2022 slots are valid. A high-occupancy slot is
  a valid slot at or above the district's 2022 95th-percentile occupancy. An onset is the first slot of a
  run of at least two such slots. A forecast origin is calm when it and the three slots before it are
  below the threshold.
