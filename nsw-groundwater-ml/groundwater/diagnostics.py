"""Post-hoc holdout diagnostic by observed sulfate interval and pH category."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def run(path):
    p = pd.read_csv(path / "out_of_sample_predictions.csv",low_memory=False)
    p = p.loc[p.split.eq("holdout")].copy()
    p["pH_class"] = np.select([p.pH.le(6.9),p.pH.gt(6.9)&p.pH.le(7.1),
                                  p.pH.gt(7.1)&p.pH.lt(7.2),p.pH.ge(7.2)],
                                 ["pH <= 6.9","6.9 < pH <= 7.1","7.1 < pH < 7.2","pH >= 7.2"],default="unclassified")
    p["SO4_interval"] = pd.cut(p.SO4,[-np.inf,10,100,1000,np.inf],labels=["<=10","10-100","100-1000",">1000"])
    rows=[]
    for key in ["pH_class","SO4_interval"]:
        for val,d in p.groupby(key,observed=True):
            for method,c in [("XGBoost","xgb_prediction_mg_L"),("Charge balance","charge_balance_prediction_mg_L")]:
                mae=mean_absolute_error(d.SO4,d[c])
                rmse=mean_squared_error(d.SO4,d[c])**0.5
                r2=r2_score(d.SO4,d[c]) if len(d)>1 and d.SO4.nunique()>1 else np.nan
                rows.append({"stratification":key,"category":val,"method":method,"n":len(d),
                             "MAE_mg_L":mae,"RMSE_mg_L":rmse,"R2":r2,
                             "mean_prediction_minus_observation_mg_L":(d[c]-d.SO4).mean()})
    out=pd.DataFrame(rows)
    out.to_csv(path / "holdout_stratified_errors.csv",index=False)
    print(out.to_string(index=False))
