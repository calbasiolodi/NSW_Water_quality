"""Run a synthetic demo or analyse your own CBE-screened groundwater."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from groundwater import diagnostics, explain, model, pca


def demo(folder):
    """Make fictional locations and chemistry with repeat observations."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    sites = np.arange(180)
    lat = -35.8 + (sites % 6) + rng.uniform(-.12, .12, len(sites))
    lon = 144.2 + (sites // 6 % 6) + rng.uniform(-.12, .12, len(sites))
    pts = pd.DataFrame(dict(name=[f"Example {i}" for i in sites[::8]],
                            lat=lat[::8]+.01, lon=lon[::8], url="synthetic"))
    i = sites.repeat(2)
    r = rng.lognormal(0, .9, len(i))
    water = pd.DataFrame(dict(No=i, Date="2000-01-01", Type="Synthetic",
                              Lat_GDA94=lat[i], Long_GDA94=lon[i],
                              pH=rng.normal(7.3, .7, len(i)), pct_err=0.))
    for key, scale in zip(model.FEATURES, [95, 4, 27, 40, 95, 140]):
        water[key] = r * scale * rng.uniform(.6, 1.4, len(i))
    water["SO4"] = np.maximum(0, model.charge_estimate(water) + rng.normal(0, 6, len(i)))
    water.to_csv(folder / "water.csv", index=False)
    pts.to_csv(folder / "mines.csv", index=False)
    return folder / "water.csv", folder / "mines.csv"


def validate(path):
    frame = pd.read_csv(path, low_memory=False)
    fields = ["Lat_GDA94", "Long_GDA94", "pct_err", "pH", "SO4", *model.FEATURES]
    missing = set(fields + ["No", "Date", "Type"]) - set(frame)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    if not np.isfinite(frame[fields].to_numpy(dtype=float)).all():
        raise ValueError("Check for missing or non-numeric chemistry and coordinates.")
    if frame.No.isna().any() or frame.groupby("No")[fields[:2]].nunique().gt(1).any().any():
        raise ValueError("Each site ID must have one coordinate pair.")
    if not (frame.Lat_GDA94.between(-38, -28) & frame.Long_GDA94.between(140, 154)).all():
        raise ValueError("Check NSW latitude and longitude in decimal degrees.")
    if frame.pct_err.abs().gt(5).any() or frame[["SO4", *model.FEATURES]].lt(0).any().any():
        raise ValueError("Use |CBE| ≤ 5% and non-negative concentrations.")
    if frame.SO4.nunique() < 2 or frame[model.FEATURES].nunique().min() < 2:
        raise ValueError("Each chemistry column needs at least two distinct values.")
    if len(np.unique(np.floor(frame[fields[:2]].values / model.BLOCK_DEG), axis=0)) < 7:
        raise ValueError("At least seven populated spatial blocks are required.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--water", type=Path)
    parser.add_argument("--mines", type=Path, help="Optional point inventory CSV")
    parser.add_argument("--radius", type=float, default=20, help="Mine proximity radius in km (default 20)")
    parser.add_argument("--trials", type=int, help="Defaults to 24 for real data, 1 for demo")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.demo and args.mines:
        parser.error("Use --water with your own inventory.")
    if args.radius <= 0 or not np.isfinite(args.radius) or args.jobs < 1 or (args.trials is not None and args.trials < 1):
        parser.error("Choose positive radius, jobs and trials.")
    out = Path("outputs") / ("demo" if args.demo else "analysis")
    water, mines = demo(out) if args.demo else (args.water, args.mines)
    validate(water)
    if mines:
        points = pd.read_csv(mines)
        if points.empty or not {"name","lat","lon","url"}.issubset(points):
            parser.error("Mine CSV needs name, lat, lon and url.")
        if not (points.lat.between(-38,-28) & points.lon.between(140,154)).all():
            parser.error("Check mine coordinates in decimal degrees.")
    pca.run(water, out / "pca")
    model.run(water, out / "model", args.trials or (1 if args.demo else 24), args.jobs)
    diagnostics.run(out / "model")
    if mines:
        explain.run(water, out / "model/xgboost_SO4_final.json", mines, args.radius, out / "shap")
    print(f"Run complete in {out}")


if __name__ == "__main__":
    main()
