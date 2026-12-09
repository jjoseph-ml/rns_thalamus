# RNS Thalamus

Analysis code for thalamic responsive neurostimulation (RNS) ECoG recordings,
plus a small web viewer for browsing recordings and results.

This repository contains code only. It includes no patient data.

## Setup

Python 3.12.

```
pip install -r requirements.txt
```

## Data location

Create a `.env` file in the project folder and point it at your data folder:

```
RNS_DATA_PATH="/path/to/data_ecog"
```

## Run the pipeline

```
python scripts/run_pipeline.py --patient <id>
python scripts/run_pipeline.py --all
```

Each step is also a separate script in `scripts/` (`001_...` to `013_...`).

## Run the web viewer

```
python -m web_v2.main
```

The viewer runs on port 5050 by default. Change it with `RNS_PORT`.

## Tests

```
python -m playwright install chromium
python -m pytest
```

Some tests compare against a reference codebase that isn't included here.
Those tests are skipped.
