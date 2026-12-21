# NSW groundwater · Sulfate prediction
The potential extraction of octathiocane ($S_8$), a commercially valuable compound that originates form Acid Mine Drainage (AMD) can be assessed by predicting sulphate levels in an AMD water quality dataset (Hasrod et al. 2024). 
In this specific project, the possible predictors are stretched even further (no Total Dissolved Solids), and only six common dissolved ions that were almost ubiquitous in the public NSW water quality dataset are used to predict sulfate at in groundwater sites, also differentiating non-mine vs mine-site adjacenet (20 km radius), as acidified groundwater can travel for tens of kilometers in a basin area. This scikit-learn (PCA), XGBoost and SHAP project tests that question across New South Wales, then uses SHAP (beeswarm plots) to evaluate in an auditable way which factors might control sulphate levels, in mine site-adjacent areas (thus affacted by AMD possibly) vs non-mine site locations to act as a check and highlight possible differences in which elements might predict sulphate level.
The focus is with common dissolved ions to predict sulfate in groundwater when datasets are limited in the ionic species. This Python (XGBoost and SHAP) project tests this both practical and research question across New South Wales, then uses SHAP to explore how the predictions vary with distance (20 km radius in this run) to mapped mines.

**23,946 samples · 7,418 site IDs · 292 spatial blocks · 1970–2014**

![Side-by-side SHAP beeswarms for samples within and beyond 20 km of selected mine points](docs/shap.png)

The model uses Na<sup>+</sup>, K<sup>+</sup>, Mg<sup>2+</sup>, Ca<sup>2+</sup>, Cl<sup>−</sup>, HCO<sub>3</sub><sup>−</sup>. Each datapoint in the beeswarm plot shows how one specific ion affected a sample’s prediction in a specific direction from the baseline (red means it has a positive loading, while blue means negative loading). This means  Both panels use the same fitted model and colour limits. Distance only determines which panel a sample appears in.

## Running the model locally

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

The demo generates 360 synthetic observations, runs one XGBoost configuration across five folds (CV5) and writes charts, trained models and CSVs to `outputs/demo/`. Open `shap/NSW_mine_proximity_SHAP.png` there to see the comparison. Demo results are fictional. The figures in this README come from the NSW analysis.

<!-- ## How the model perfoms -->

A spatial split reserved 59 geographic blocks containing 3,783 observations. Within the remaining 233 blocks, five-fold grouped cross-validation ranked 24 configurations by mean fold RMSE. Each sampling site stayed in a single fold. Data were pre-processed with PHREEQC to evaluate charge balance error and discard those with more than 5% discrepancy.

| Evaluation | Method | R² | RMSE (mg/L) | MAE (mg/L) |
| --- | --- | ---: | ---: | ---: |
| Held-out blocks | XGBoost | 0.920 | 118.5 | 50.7 |
| Held-out blocks | Charge balance | 0.893 | 136.9 | 48.2 |
| Pooled tuning folds | XGBoost | 0.768 | 231.7 | 57.3 |
| Pooled tuning folds | Charge balance | 0.894 | 156.9 | 43.2 |

XGBoost reduced large errors on the held-out blocks. A simple estimate from the imbalance between measured cations and anions achieved a lower average absolute error in both evaluations. Performance varied across regions, so the single holdout score gives an optimistic impression of typical accuracy.

![Predicted and observed sulfate for XGBoost and the charge balance benchmark](docs/validation.png)

[View fold results](docs/scores.csv) · [Inspect the winning configuration](docs/parameters.json) · [Compare PCA scalers](docs/pca.png)

## What varies within a 20 km radius from mine sites

The set up 20 km screen puts 3,779 samples from 1,328 site IDs (NSW data) inside the radius and 20,167 samples from 6,090 IDs outside. Every individual measurement in the data tables keeps its original sulfate prediction and SHAP contributions when the cutoff distance changes.

![Difference in average SHAP magnitude between groups at two radii](docs/radius.png)

Na<sup>+</sup> and Cl<sup>−</sup> show significant differences at 20 km suggesting factors that might be due to lithology and mine activity freeing up these elements from waste rock.  HCO<sub>3</sub><sup>−</sup> conversely changes direction. At 5 km its average absolute contribution was 10.3 mg/L higher inside the radius when each site had equal weight. At 20 km it was 2.4 mg/L lower. The added 5–20 km band contains 3,551 samples. Their median measured sulfate was 24.98 mg/L, the same as the group beyond 20 km.

The inventory covers 113 selected points. Some samples might predate mining, other originate after mine closure, and some mines are missing. A circle can cross catchment boundaries and include disconnected aquifers. The comparison measures proximity only. Determining whether mine drainage reaches a bore would require groundwater flow and aquifer data. [Compare the 2, 5, 10 and 20 km screens](docs/sensitivity.csv).
Breaking down by mine activity status would produce a too limited dataset to use CV5.

## Run your own analysis

Prepare the [input CSVs](data/README.md). The analysis starts after PHREEQC charge-balance error evaluation to discard poor quality measurements.

```sh
python run.py --water data/water.csv --mines data/mines.csv --radius 20 --trials 24 --jobs 4
```

Omit `--mines` to run PCA and validation alone. Each run writes to the same `outputs/analysis/` subfolders. Save previous outputs elsewhere before rerunning. Skipping the mine step leaves any previous SHAP files in place.

| Folder | Contents |
| --- | --- |
| `pca/` | Standard and robust scaling, scores, loadings and explained variance |
| `model/` | Search results, spatial assignments, predictions, errors by pH and sulfate range, evaluation model and full-data refit |
| `shap/` | Site distances, sample contributions, radius sensitivity and two beeswarm scales |

## Design choices

- PCA uses raw concentrations with recorded zeros retained. XGBoost uses the original six ions directly. The model excludes pH, total dissolved solids, derived sulfate ratios and coordinates, to avoid some degree of autocorrelation and also multicollinearity (e.g., dissolved solids and sulfate).
- The 0.5° grid keeps repeated observations together. Sites across adjacent block boundaries can still be close.
- Filtering to an absolute charge balance error of 5% or less selects waters where sulfate is already constrained by the other ions. Accuracy on raw measurements including lower quality measurements remains unknown.
- Native XGBoost TreeSHAP explains the final full-data refit before negative estimates are clipped to zero. The validation figures use a separate model trained without the held-out blocks.

The repository includes aggregate results and a synthetic demo. The model was trained with help of ChatGPT Astra 6.3.
