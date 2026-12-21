"""Explain a fitted sulfate model with native TreeSHAP."""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.neighbors import BallTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize


def nearest(coords, mines):
    """Return distance in km and index of nearest point, both in input order."""
    tree = BallTree(np.radians(mines), metric="haversine")
    distance, index = tree.query(np.radians(coords), k=1)
    return distance.ravel() * 6371.0088, index.ravel()


def run(path, model_path, inventory, radius, out):
    out.mkdir(parents=True, exist_ok=True)
    mines = pd.read_csv(inventory)
    d = pd.read_csv(path, low_memory=False)
    m=xgb.Booster()
    m.load_model(model_path)
    f=m.feature_names
    assert f==['Na','K','Mg','Ca','Cl','HCO3']
    X=d[f].astype('float32')
    assert np.isfinite(X).all().all() and d.pct_err.abs().le(5).all()
    loc=['Lat_GDA94','Long_GDA94']
    assert d.groupby('No')[loc].nunique().max().max()==1 and d.No.notna().all()
    assert mines.lat.between(-38,-28).all() and mines.lon.between(140,154).all()
    km,idx=nearest(d[loc].values,mines[['lat','lon']].values)
    near=km<=radius
    if near.all() or not near.any():
        raise ValueError("Both groups need samples. Check the radius and inventory.")
    a=d[['No','Date','Type',*loc,'pH','SO4',*f]].copy()
    a.insert(0,'source_row',d.index)
    a['nearest_listed_mine']=mines.name.values[idx.ravel()]
    a['mine_source']=mines.url.values[idx.ravel()]
    a['distance_km']=km
    a['proximity']=np.where(near,'near','outside')
    a['observations']=a.groupby('No').No.transform('size')
    site=a.drop_duplicates('No')
    site[['No',*loc,'nearest_listed_mine','mine_source','distance_km','proximity','observations']].sort_values('distance_km').to_csv(out/'sites.csv',index=False)
    print(len(mines),site.proximity.value_counts(),a.proximity.value_counts(),flush=True)
    dm=xgb.DMatrix(X)
    v=m.predict(dm,pred_contribs=True,approx_contribs=False)
    raw=m.predict(dm,output_margin=True)
    error=np.abs(v.astype(float).sum(1)-raw)
    assert np.allclose(v.astype(float).sum(1),raw,atol=.02,rtol=1e-5)
    print('max abs error',error.max(),'base',v[0,-1])
    a['raw_prediction']=raw
    a['clipped_prediction']=np.maximum(raw,0)
    a['baseline']=v[:,-1]
    S=v[:,:-1]
    for j,k in enumerate(f):a['SHAP_'+k]=S[:,j]
    a.to_csv(out/'observations_SHAP.csv',index=False)
    rows=[]
    for r in sorted(set([2,5,10,20,radius])):
     for label,mask in [('near',km<=r),('outside',km>r)]:
        if not mask.any():continue
        z=pd.DataFrame(abs(S[mask]),columns=f)
        bysite=z.groupby(a.No.values[mask]).mean()
        for k in f:rows.append([r,label,len(z),len(bysite),k,z[k].mean(),bysite[k].mean()])
    table=pd.DataFrame(rows,columns=['radius_km','group','samples','site_IDs','ion','mean_abs_SHAP','site_balanced_mean_abs_SHAP'])
    table.to_csv(out/'sensitivity.csv',index=False)
    print(table[table.radius_km==radius].to_string(index=False))
    print(table.query("group=='near' and ion=='Na'"))
    print(a[near].groupby('nearest_listed_mine').No.agg(['size','nunique']).sort_values('size',ascending=False).head(12))
    rng=np.random.default_rng(42)
    cmap=LinearSegmentedColormap.from_list('ion',['#0079cd','#7048ab','#e2005b'])
    order=np.argsort(-np.mean(abs(S),axis=0))
    def draw(linear):
     fig,axes=plt.subplots(1,2,figsize=(14,6.8),sharex=True,sharey=True)
     fig.subplots_adjust(left=.075,right=.925,bottom=.205,top=.77,wspace=.16)
     fig.text(.075,.927,'How major ions contribute to predicted sulfate',fontsize=21,weight='bold',color='#112d40')
     fig.text(.075,.872,f'NSW groundwater   /   {len(mines)} selected mine points   /   One XGBoost model   /   Baseline {v[0,-1]:.1f} mg/L',fontsize=12,color='#42576a')
     lim=abs(S).max()*1.05
     for ax,mask,title in zip(axes,[near,~near],[f'Within {radius:g} km',f'Beyond {radius:g} km']):
        ax.set_title(f'{title}     •     {mask.sum():,} samples from {d.No[mask].nunique():,} sites',loc='left',fontsize=12,weight='bold',pad=13)
        ax.set(xlim=(-lim,lim),ylim=(-.58,5.58))
        if not linear:
            ax.set_xscale('symlog',linthresh=10)
            ticks=[i for i in [-5000,-1000,-100,-10,0,10,100,1000,5000] if abs(i)<lim]
            ax.set_xticks(ticks,[str(i).replace('-','−') for i in ticks])
        ax.set_yticks(range(5,-1,-1),[{'HCO3':'HCO₃'}.get(f[i],f[i]) for i in order])
        ax.tick_params(axis='y',labelleft=True,length=0,pad=8,labelsize=12)
        ax.tick_params(axis='x',labelsize=9,length=3,color='#95a4b2')
        ax.spines[:].set_visible(False)
        ax.axvline(0,c='#7b8793',lw=1)
        ax.grid(axis='y',ls=':',color='#ccd4da')
        ax.set_axisbelow(True)
        for y,j in zip(range(5,-1,-1),order):
            x=S[mask,j]
            val=X.values[mask,j]
            lo,hi=np.percentile(X.values[:,j],[5,95])
            colors=cmap(Normalize(lo,hi,clip=True)(val))
            tx=ax.xaxis.get_transform().transform(x)
            bins=np.round(tx/max(abs(tx).max(),1e-6)*95).astype(int)
            off=np.zeros(len(x))
            for b in np.unique(bins):
                ix=np.where(bins==b)[0]
                rng.shuffle(ix)
                n=len(ix)
                if n>1:off[ix]=np.linspace(-1,1,n)*min(.41,.048*np.sqrt(n-1))
            ix=rng.permutation(len(x))
            ax.scatter(x[ix],y+off[ix],c=colors[ix],s=11 if mask.sum()<2000 else 4,alpha=.82 if mask.sum()<2000 else .58,lw=0)
     cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(),cmap=cmap),cax=fig.add_axes([.943,.23,.009,.51]))
     cb.outline.set_visible(False)
     cb.set_ticks([0,1],labels=['Low','High'])
     cb.set_label('Ion concentration',labelpad=-7)
     fig.text(.5,.115,'SHAP contribution to sulfate (mg/L)'+('' if linear else '   •   Symmetric log scale, linear within ±10 mg/L'),ha='center',fontsize=11)
     fig.text(.075,.044,'Each dot represents one sample. Colours use the same 5th–95th percentile range per ion across both groups. Mine coverage is incomplete.',fontsize=10,color='#445a69')
     fig.savefig(out/('SHAP_linear.png' if linear else 'NSW_mine_proximity_SHAP.png'),dpi=200)

     plt.close(fig)
    draw(False)
    draw(True)
    compare_radii(table, out)


def compare_radii(table, out):
    """Contrast the 5 and 20 km screens, giving each site ID equal weight."""
    column = "site_balanced_mean_abs_SHAP"
    values = table.pivot(index=["radius_km", "ion"], columns="group", values=column)
    gap = (values["near"] - values["outside"]).unstack("radius_km")
    if not {5, 20}.issubset(gap.columns) or gap[[5, 20]].isna().any().any():
        return
    gap = gap.loc[["Na", "Cl", "Mg", "Ca", "HCO3", "K"]]
    gap.to_csv(out / "site_balanced_gaps.csv")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.subplots_adjust(left=.12, right=.96, top=.77, bottom=.21)
    fig.text(.055, .91, "How the mine radius changes the comparison",
             fontsize=18, weight="bold", color="#102d44")
    fig.text(.055, .842, "Mean absolute SHAP inside minus outside the radius, with equal weight per site",
             fontsize=11, color="#405970")
    y = np.arange(len(gap))[::-1]
    ax.axvline(0, color="#577081", lw=1)
    ax.hlines(y, gap[5], gap[20], color="#c1cdd7", lw=2.5)
    for radius, color, marker, offset in [(5, "#a85616", "s", 9), (20, "#086b82", "o", -15)]:
        ax.scatter(gap[radius], y, s=62, marker=marker, c=color, zorder=3, label=f"{radius} km")
        for v, row in zip(gap[radius], y):
            ax.annotate(f"{v:+.1f}", (v, row), xytext=(0, offset), textcoords="offset points",
                        color=color, ha="center", fontsize=9, weight="bold")
    ax.set_yticks(y, ["Na", "Cl", "Mg", "Ca", "HCO₃", "K"])
    ax.set_ylim(-.55, 5.55)
    ax.margins(x=.06)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="x", color="#e1e9ed")
    ax.set_axisbelow(True)
    ax.set_xlabel("Difference in contribution magnitude (mg/L of sulfate)", labelpad=9)
    fig.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .002))
    fig.savefig(out / "radius.png", dpi=170)
    plt.close(fig)

