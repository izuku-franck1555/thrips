# Thrips screening framework — code

Code for a crop-centric, bidirectional screening framework for thrips: occurrence cleaning → screening-set curation → a bidirectional climate screen (within-envelope MESS fraction + ExDet-2). Data are not included; obtain them from the sources below.

## Layout (`scripts/`)
- **Data prep** — `coordinate_cleaner.py`, `taxonomy_harmonizer.py`, `spatial_thinner.py`
- **Screening set** — `phase4/redesign/watchlist_rescope/score_watchlist.py`
- **Climate-screen engine** — `phase4/lib/` (`mess`, `exdet`, `track1`, `thinning`, `accessible_area`, `predictors`) and `phase4/redesign/layer2_execution.py` + the envelope/run scripts
- **Config** — `config.py`, `phase4/config.py`

## Data sources
GBIF, iNaturalist, WorldClim 2.1 + CMIP6, MapSPAM v2.0, Natural Earth, EPPO, CABI.

## Run
Python ≥ 3.11 · `pip install -r requirements.txt` · run modules as a package from the repo root.
