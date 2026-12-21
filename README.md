# NSW groundwater · Sulfate prediction
The potential extraction of octathiocane $`\mathrm{S_8}`$, a commercially valuable compound that Acid Mine Drainage (AMD) can be assessed by predicting sulphate levels in an AMD water quality dataset (Hasrod et al. 2024). 
In this project derived, the possible predictors are stretched even further (no Total Dissolved Solids, and only six common dissolved ions that were almost ubiquitous in the public NSW water quality dataset to predict sulfate at groundwater sites the model has never seen? This scikit-learn (PCA), XGBoost and SHAP project tests that question across New South Wales, then uses SHAP (beeswarm plots) to evaluate in an auditable way which factors might control sulphate levels, in mine site-adjacent areas (thus affacted by AMD possibly) vs non-mine site locations to act as a check and highlight possible differences in which elements might predict sulphate level.

**23,946 samples · 7,418 site IDs · 292 spatial blocks · 1970–2014**

![Side-by-side SHAP beeswarms for samples within and beyond 5 km of selected mine points](docs/shap.png)

The model uses Na+, K+, Mg+, Ca+, Cl- and HCO3-. Each datapoint for each individual ion shows how one ion affected a specicif sample’s prediction above or below the model baseline. Both panels use the same fitted model and colour limits. Distance from the mine site only determines which panel a sample appears in.

## Try it locally

Use Python 3.12 or newer. From the project directory, create a virtual environment and activate it.

```sh
python -m venv .venv
# macOS or Linux
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
```

```sh
python -m pip install -r requirements.txt
python run.py --demo
python -m unittest discover -s tests -v
```

The demo generates 360 synthetic observations, runs one XGBoost configuration across five folds and writes charts, trained models and CSVs to `outputs/demo/`. Open `shap/NSW_mine_proximity_SHAP.png` there to see the comparison. Demo results are fictional. The figures in this README come from the NSW analysis.

## How well did it work?

A spatial split reserved 59 geographic blocks containing 3,783 observations. Within the remaining 233 blocks, five-fold grouped cross-validation ranked 24 configurations by mean fold RMSE. Each sampling site stayed in a single fold.

| Evaluation | Method | R² | RMSE (mg/L) | MAE (mg/L) |
| --- | --- | ---: | ---: | ---: |
| Held-out blocks | XGBoost | 0.920 | 118.5 | 50.7 |
| Held-out blocks | Charge balance | 0.893 | 136.9 | 48.2 |
| Pooled tuning folds | XGBoost | 0.768 | 231.7 | 57.3 |
| Pooled tuning folds | Charge balance | 0.894 | 156.9 | 43.2 |

XGBoost reduced large errors on the held-out blocks. A simple estimate from the imbalance between measured cations and anions achieved a lower average absolute error in both evaluations. Performance varied across regions, so the single holdout score gives an optimistic impression of typical accuracy.

![Predicted and observed sulfate for XGBoost and the charge balance benchmark](docs/validation.png)

[View fold results](docs/scores.csv) · [Inspect the winning configuration](docs/parameters.json) · [Compare PCA scalers](docs/pca.png)

## What changes near mines?

At a 5 km cutoff, 228 observations from 152 site IDs fell near a listed mine. The other 23,718 observations came from 7,266 site IDs. The mean absolute bicarbonate contribution was 30.4 mg/L near mines and 14.5 mg/L farther away. Giving each site equal weight narrowed the difference to 27.1 versus 16.9 mg/L.

The mine list covers 113 selected points. Some samples predate mining and some mines are missing. The groups describe geographic proximity only. The comparison cannot identify acid mine drainage or establish a mining effect. [Explore the 2, 5, 10 and 20 km sensitivity results](docs/sensitivity.csv).

## Run your own analysis

Prepare the [input CSVs](data/README.md). The analysis starts after PHREEQC charge-balance screening.

```sh
python run.py --water data/water.csv --mines data/mines.csv --radius 5 --trials 24 --jobs 4
```

Omit `--mines` to run PCA and validation alone. Each run writes to the same `outputs/analysis/` subfolders. Save previous outputs elsewhere before rerunning. Skipping the mine step leaves any previous SHAP files in place.

| Folder | Contents |
| --- | --- |
| `pca/` | Standard and robust scaling, scores, loadings and explained variance |
| `model/` | Search results, spatial assignments, predictions, errors by pH and sulfate range, evaluation model and full-data refit |
| `shap/` | Site distances, sample contributions, radius sensitivity and two beeswarm scales |

## Design choices

- PCA uses raw concentrations with recorded zeros retained. XGBoost uses the original six ions directly. The model excludes pH, total dissolved solids, derived sulfate ratios and coordinates.
- The 0.5° grid keeps repeated observations together. Sites across adjacent block boundaries can still be close.
- Filtering to an absolute charge balance error of 5% or less selects waters where sulfate is already constrained by the other ions. Accuracy on unscreened samples remains unknown.
- Native XGBoost TreeSHAP explains the final full-data refit before negative estimates are clipped to zero. The validation figures use a separate model trained without the held-out blocks.

The repository includes aggregate results and a synthetic demo. The original datasets and trained models stay local.
