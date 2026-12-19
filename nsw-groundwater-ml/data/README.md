# Bring your own data

Put local input files in this directory. Git ignores them. Use a single header row and decimal points.

| Water CSV column | Meaning |
| --- | --- |
| `No` | Stable sampling site ID with one coordinate pair per ID |
| `Date`, `Type` | Sampling date and water source type, retained for reporting |
| `Lat_GDA94`, `Long_GDA94` | GDA94 latitude and longitude in decimal degrees, EPSG 4283 |
| `pct_err` | Signed PHREEQC charge balance error in percent, from −5 to +5 inclusive |
| `pH` | Measured pH |
| `Na`, `K`, `Mg`, `Ca`, `Cl`, `HCO3`, `SO4` | Non-negative concentrations in mg/L, sulfate reported as SO₄ |

Start with a screened CSV. PHREEQC runs upstream. The original workflow matched solution numbers to PHREEQC selected output before applying the error threshold. The software keeps zeros and requires complete numeric inputs. Include at least seven occupied 0.5° blocks and enough observations for meaningful validation in each. Preserve the row order to reproduce a particular run.

An optional mine inventory needs `name,lat,lon,url`. Supply one point per record with geographic coordinates aligned to the groundwater data and a source URL for auditing. Both sides of the cutoff must contain samples. The distance calculation uses a sphere of radius 6,371.0088 km and applies no datum transformation. QGIS can import the resulting `sites.csv` with longitude as X and latitude as Y.

The example figures use the project owner's NSW hydrogeochemistry export and a partial selection of 113 points from [Mindat](https://www.mindat.org/) and [Global Energy Monitor](https://www.gem.wiki/). The original groundwater catalogue identifier was unavailable. Raw records, point inventories and fitted models are excluded. Reproducing the exact NSW results requires the original screened data and the same mine list. The synthetic demo generates fictional chemistry with a placeholder CBE of zero for software testing.
