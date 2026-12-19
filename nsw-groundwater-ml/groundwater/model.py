"""Predict SO4 (mg/L) from six complete major-ion concentrations using XGBoost.
No pH, TDSc, CBE, coordinates, derived ratios, or saturation indices are predictors.
Coordinates define spatial groups only. Use a locked 20% block holdout and five
GroupKFold CV folds on the remaining blocks for reproducible hyperparameter tuning.
Run through python run.py.
Dependencies: xgboost, numpy, pandas, scikit-learn, matplotlib.
"""
from pathlib import Path

import json
import time
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterSampler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

FEATURES = ["Na", "K", "Mg", "Ca", "Cl", "HCO3"]
SEED = 42
BLOCK_DEG = 0.5

def metrics(y, pred):
    return {"RMSE_mg_L": float(np.sqrt(mean_squared_error(y,pred))),
            "MAE_mg_L": float(mean_absolute_error(y,pred)),
            "R2": float(r2_score(y,pred)),
            "RMSLE": float(np.sqrt(np.mean((np.log1p(y)-np.log1p(pred))**2)))}

def charge_estimate(X):
    # mg/L divided by equivalent weight (mg/meq), multiplied by sulfate eq weight.
    # Does not use observed SO4 or pH; other ions, activities and sampling errors ignored.
    imbalance = X.Na/22.98977 + X.K/39.0983 + X.Mg/12.1525 + X.Ca/20.039 - X.Cl/35.453 - X.HCO3/61.0168
    return np.maximum(0.,48.03*imbalance.to_numpy())

def make_model(params, jobs):
    return xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist",
                            random_state=SEED, n_jobs=jobs, verbosity=0, **params)

def fit_predict(params, X_train, y_train, X_val, jobs):
    model = make_model(params,jobs)
    model.fit(X_train,y_train)
    return model, np.maximum(0.,model.predict(X_val).astype(float))

def run(path,out,n_trials,jobs):
    out.mkdir(parents=True,exist_ok=True)
    df = pd.read_csv(path,low_memory=False)
    num = df[FEATURES+["SO4","Lat_GDA94","Long_GDA94","pct_err"]].apply(pd.to_numeric,errors="coerce")
    assert np.isfinite(num.to_numpy()).all(), "Missing/nonfinite input: inspect before proceeding."
    assert num.pct_err.abs().le(5).all(), "Source includes CBE failures."
    assert num[FEATURES+["SO4"]].ge(0).all().all()
    X = num[FEATURES].astype(np.float32)
    y = num.SO4.to_numpy(dtype=float)
    groups = (np.floor(num.Lat_GDA94/BLOCK_DEG).astype(int).astype(str) + "_" +
              np.floor(num.Long_GDA94/BLOCK_DEG).astype(int).astype(str)).to_numpy()
    tr, te = next(GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=SEED).split(X,y,groups))
    assert not set(groups[tr]).intersection(groups[te])
    assert not set(df.No.iloc[tr]).intersection(df.No.iloc[te])
    Xtr,ytr,gtr = X.iloc[tr],y[tr],groups[tr]
    folds = list(GroupKFold(n_splits=5).split(Xtr,ytr,gtr))
    for a,b in folds:
        assert not set(gtr[a]).intersection(gtr[b])
        assert not set(df.No.iloc[tr[a]]).intersection(df.No.iloc[tr[b]])
    print(f"{len(df)} rows; {len(set(groups))} spatial blocks; tuning {len(tr)}; untouched holdout {len(te)}",flush=True)
    print("5 validation-fold sizes:",[len(b) for _,b in folds],flush=True)

    space = {"n_estimators":[300,500,800,1200],
             "learning_rate":[0.025,0.05,0.075,0.1],
             "max_depth":[3,4,5,6,8],
             "min_child_weight":[1,3,5,10],
             "subsample":[0.75,0.9,1.0],
             "colsample_bytree":[0.75,0.9,1.0],
             "reg_alpha":[0.0,0.1,1.0,5.0],
             "reg_lambda":[1.,3.,10.,30.],
             "gamma":[0.,0.5,2.]}
    default = {"n_estimators":500,"learning_rate":0.05,"max_depth":5,"min_child_weight":3,
               "subsample":0.9,"colsample_bytree":1.,"reg_alpha":0.,"reg_lambda":3.,"gamma":0.}
    candidates = [default]
    if n_trials > 1:
        candidates.extend(ParameterSampler(space, n_iter=n_trials-1, random_state=SEED))
    search_rows, cv_rows, best = [], [], None
    start=time.perf_counter()
    for i,params in enumerate(candidates,1):
        # Cast numpy scalar parameter sampling outputs to primitive Python values.
        params={k:v.item() if isinstance(v,np.generic) else v for k,v in params.items()}
        oof=np.empty(len(tr))
        fold_metrics=[]
        for j,(a,b) in enumerate(folds,1):
            _,pv=fit_predict(params,Xtr.iloc[a],ytr[a],Xtr.iloc[b],jobs)
            oof[b]=pv
            m=metrics(ytr[b],pv)
            fold_metrics.append(m)
            cv_rows.append({"trial":i,"fold":j,"n_validation":len(b),**m})
        means={f"mean_{k}":float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0]}
        sds={f"sd_{k}":float(np.std([m[k] for m in fold_metrics],ddof=1)) for k in fold_metrics[0]}
        row={"trial":i,**params,**means,**sds}
        search_rows.append(row)
        if best is None or means["mean_RMSE_mg_L"] < best["mean_RMSE_mg_L"]:
            best={**row,"params":params,"oof":oof.copy()}
        pd.DataFrame(search_rows).sort_values("mean_RMSE_mg_L").to_csv(out/"hyperparameter_search.csv",index=False)
        pd.DataFrame(cv_rows).to_csv(out/"all_cv_folds.csv",index=False)
        print(f"Trial {i:02}/{len(candidates)}  CV RMSE {means['mean_RMSE_mg_L']:.2f}  best {best['mean_RMSE_mg_L']:.2f}  elapsed {time.perf_counter()-start:.0f}s",flush=True)
    params=best["params"]
    # The holdout has not participated in selection.
    evaluation,pte=fit_predict(params,Xtr,ytr,X.iloc[te],jobs)
    evaluation.save_model(out/"xgboost_holdout_evaluation_model.json")
    baseline=charge_estimate(X)
    median=np.full(len(te),np.median(ytr))
    rows=[]
    assignments=np.full(len(df),"holdout",dtype=object)
    fold_assign=np.zeros(len(df),int)
    pred=np.full(len(df),np.nan)
    pred[tr]=best["oof"];pred[te]=pte
    for j,(a,b) in enumerate(folds,1):
        idx=tr[b];assignments[idx]="tuning_CV";fold_assign[idx]=j
        for name,pv in [("XGBoost",pred[idx]),("Charge balance",baseline[idx]),
                        ("Train median",np.full(len(idx),np.median(ytr[a])))]:
            rows.append({"split":f"CV fold {j}","method":name,"n":len(idx),**metrics(y[idx],pv)})
    for name,pv in [("XGBoost",pred[tr]),("Charge balance",baseline[tr])]:
        rows.append({"split":"Pooled CV OOF (tuning)","method":name,"n":len(tr),**metrics(ytr,pv)})
    for name,pv in [("XGBoost",pte),("Charge balance",baseline[te]),("Train median",median)]:
        rows.append({"split":"Independent spatial holdout","method":name,"n":len(te),**metrics(y[te],pv)})
    metric_df=pd.DataFrame(rows)
    metric_df.to_csv(out/"validation_metrics.csv",index=False)
    print(metric_df.loc[metric_df["split"].isin(["Pooled CV OOF (tuning)","Independent spatial holdout"])].to_string(index=False),flush=True)
    print("Best parameters:",params,flush=True)
    audit=df[["No","Date","Type","Lat_GDA94","Long_GDA94","pH","SO4","pct_err"]].copy()
    audit.insert(0,"source_row",df.index)
    audit["spatial_block"]=groups
    audit["split"]=assignments
    audit["cv_fold"]=fold_assign
    audit["xgb_prediction_mg_L"]=pred
    audit["charge_balance_prediction_mg_L"]=baseline
    audit["xgb_residual_mg_L"]=pred-y
    audit.to_csv(out/"out_of_sample_predictions.csv",index=False)
    # Deployable model: after the holdout assessment, refit on all CBE-passed data.
    final=make_model(params,jobs)
    final.fit(X,y)
    final.save_model(out/"xgboost_SO4_final.json")
    gains=evaluation.get_booster().get_score(importance_type="gain")
    importance=pd.DataFrame({"variable":FEATURES,"mean_split_gain":[gains.get(f,0.) for f in FEATURES]})
    importance["relative_gain"]=importance.mean_split_gain/importance.mean_split_gain.sum()
    importance.sort_values("relative_gain",ascending=False).to_csv(out/"feature_importance.csv",index=False)
    metadata={"features":FEATURES,"target":"SO4 (mg/L)","input":path.name,
              "training_rows":int(len(tr)),"holdout_rows":int(len(te)),
              "n_blocks":len(set(groups)),"holdout_blocks":len(set(groups[te])),
              "block_size_degrees":BLOCK_DEG,"seed":SEED,"n_trials":len(candidates),
              "cv_folds":5,"selection_metric":"mean fold RMSE in mg/L",
              "best_trial":best["trial"],"best_parameters":params,
              "mean_cv_metrics":{k:v for k,v in best.items() if k.startswith("mean_") or k.startswith("sd_")},
              "holdout_metrics":metrics(y[te],pte),"xgboost_version":xgb.__version__,
              "sklearn_version":sklearn.__version__,"target_transform":"none; predictions clipped at zero",
              "excluded":["pH","TDSc","SO4-derived variables","CBE","coordinates as predictors","sparse trace/minor constituents"],
              "caution":"CBE filtering conditions the target on predictor ions. Performance applies to CBE-passed data, not independent AMD source identification. Spatial blocks have no buffer."}
    (out/"best_parameters.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")

    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(11.2,5.6),constrained_layout=True)
    maxv=max(y[te].max(),pte.max(),baseline[te].max())
    limit=max(1., np.ceil(np.log10(1+maxv)*2)/2)
    bins=np.linspace(0,limit,51)
    Hs=[]
    for ax, name, pp in [(axes[0],"XGBoost",pte),(axes[1],"Major-ion charge balance",baseline[te])]:
        h,_,_=np.histogram2d(np.log10(1+y[te]),np.log10(1+pp),bins=[bins,bins])
        Hs.append(h)
    norm=LogNorm(vmin=1,vmax=max(2,max(h.max() for h in Hs)))
    for ax,name,pp,H in zip(axes,["XGBoost","Major-ion charge balance"],[pte,baseline[te]],Hs):
        hm=ax.pcolormesh(bins,bins,np.ma.masked_equal(H.T,0),cmap="viridis",norm=norm)
        ax.plot([0,limit],[0,limit],ls="--",color="#d55e00",lw=1.4,label="1:1")
        ticks=[0,1,10,100,1000,10000]
        ticks=[v for v in ticks if np.log10(1+v)<=limit]
        pos=np.log10(1+np.array(ticks))
        ax.set_xticks(pos,[f"{v:,}" for v in ticks]);ax.set_yticks(pos,[f"{v:,}" for v in ticks])
        ax.set(xlim=(0,limit),ylim=(0,limit),xlabel="Observed sulfate (mg/L)",ylabel="Predicted sulfate (mg/L)")
        ax.set_aspect("equal")
        ax.set_title(name,fontweight="bold")
        m=metrics(y[te],pp)
        ax.text(.035,.96,f"R² = {m['R2']:.3f}\nRMSE = {m['RMSE_mg_L']:.1f} mg/L\nMAE = {m['MAE_mg_L']:.1f} mg/L",
                transform=ax.transAxes,va="top",ha="left",bbox={"facecolor":"white","alpha":.88,"edgecolor":"none"})
    fig.colorbar(hm,ax=axes,label="Observations per bin")
    fig.suptitle(f"Independent spatial holdout | {len(te):,} samples in {len(set(groups[te]))} blocks\n"
                 "Both axes log(1 + concentration); tick labels in mg/L",fontweight="bold",fontsize=13)
    fig.savefig(out/"NSW_SO4_holdout_validation.png",dpi=225,facecolor="white")
    plt.close(fig)
