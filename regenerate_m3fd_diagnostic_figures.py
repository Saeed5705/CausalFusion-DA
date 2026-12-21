"""Regenerate four historical diagnostic figures alongside final reported AP.

The Excel workbook provides aggregate reported metrics, not ROI tensors,
counterfactual risk measurements, or reliability targets. No diagnostic
data are altered, rescaled or generated to match the spreadsheet.
"""
import argparse
import io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from openpyxl import load_workbook

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--diagnostics",type=Path,default=Path("diagnostic_full.zip"),
                    help="Original diagnostic data ZIP, not the ZIP of plotted figures")
parser.add_argument("--excel",type=Path,default=Path("CausalFusion_DA_Results_Tables(1).xlsx"))
parser.add_argument("--output",type=Path,default=Path("updated_m3fd_diagnostic_figures"))
args=parser.parse_args()
root=args.output
if root.exists():
    parser.error("Output already exists. Choose a new --output directory.")
z=zipfile.ZipFile(args.diagnostics)
wb=load_workbook(args.excel,read_only=True,data_only=True)
try:
    a0=next(row for row in wb["2 Ablation"].values if row[0]=="A0")
    overall=next(row for row in wb["1 Cross-domain"].values if isinstance(row[0],str) and "M3FD" in row[0] and "FLIR" in row[0])
    ap_ablation,ap5095_ablation=float(a0[6]),float(a0[7])
    ap_overall=float(overall[1])
finally:
    wb.close()
root.mkdir(parents=True,exist_ok=False)
def load(name):
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(name))))
r=load("object_reliability.csv")
s=load("single_intervention_responses.csv")
j=load("joint_intervention_responses.csv")
c=load("sample_coverage.csv")
meta=json.loads(z.read(next(n for n in z.namelist() if n.endswith("diagnostic_metadata.json"))))
key=["domain","image_index","object_index"]
assert len(r)==meta["objects"] and len(s)==len(r)*12 and len(j)==len(r)*36
assert not r.duplicated(key).any() and not s.duplicated(key+["family_id","severity"]).any() and not j.duplicated(key+["rgb_family","thermal_family","rgb_severity","thermal_severity"]).any()
for d in (r,s,j):
    assert np.isfinite(d.select_dtypes("number")).all().all()
assert np.allclose(s.measured_response,(s.intervened_risk-s.clean_risk)/np.array(meta["scales"]["sk"])[s.family_id],atol=1e-4)
assert np.allclose(j.measured_interaction,(j.joint_risk-j.rgb_only_risk-j.thermal_only_risk+j.clean_risk)/meta["scales"]["si"],atol=4e-4)
domains=["source_train","target_train"]
names=["M3FD source (GT)","FLIR target (teacher)"]
colors=["#21618C","#C46A23"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.labelsize":10,"axes.titlesize":11,"pdf.fonttype":42,"figure.dpi":130})
def save(fig,name):
    # This figure-level note intentionally separates checkpoint provenance
    # from the user's later spreadsheet result.
    note=("Earlier-run diagnostic measurements | Final reported Excel A0: "
          f"mAP50 {ap_ablation:.2f}%, mAP50:95 {ap5095_ablation:.2f}% (Table 2)")
    fig.text(.5,-.025,note,ha="center",va="top",fontsize=8.5,color="#424242")
    fig.savefig(root/(name+".png"),dpi=600,bbox_inches="tight",facecolor="white")
    fig.savefig(root/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)
def label(ax,letter,title):
    ax.set_title(f"({letter}) {title}",loc="left",fontweight="bold")
def interval(g,col):
    # Image-cluster bootstrap, weighted by number of objects (not independent rows).
    a=g.groupby("image_index")[col].agg(["sum","count"]).to_numpy()
    rng=np.random.default_rng(42)
    draws=a[rng.integers(len(a),size=(1000,len(a)))]
    vals=draws[:,:,0].sum(1)/draws[:,:,1].sum(1)
    return g[col].mean(),*np.quantile(vals,[.025,.975])

# PSIR curves: identifiers retained because intervention operator source is not attached.
fig,axs=plt.subplots(2,3,figsize=(12,7),layout="constrained",sharex=True)
for k,ax in enumerate(axs.flat):
    for dom,co in zip(domains,colors):
        g=s[(s.domain==dom)&(s.family_id==k)]
        for col,ls,marker in [("measured_response","-","o"),("predicted_response","--","s")]:
            vals=np.array([interval(g[g.severity==v],col) for v in [.25,.5]])
            ax.errorbar([.25,.5],vals[:,0],yerr=[vals[:,0]-vals[:,1],vals[:,2]-vals[:,0]],color=co,linestyle=ls,marker=marker,capsize=3)
    ax.axhline(0,color=".6",lw=.7);ax.set_xticks([.25,.5]);ax.grid(alpha=.18)
    label(ax,chr(97+k),f"{'RGB' if k<3 else 'Thermal'} family {k}")
    if k%3==0: ax.set_ylabel("Normalized risk contrast")
    if k>=3: ax.set_xlabel("Intervention severity")
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([0],[0],color=co,label=nm) for co,nm in zip(colors,names)]+[Line2D([0],[0],color=".25",ls="-",marker="o",label="Measured"),Line2D([0],[0],color=".25",ls="--",marker="s",label="Predicted")],loc="outside upper center",ncol=4,frameon=False)
save(fig,"Fig_PSIR_Response")

# reliability audit: all reference q zero; do not show meaningless R² for q.
fig,axs=plt.subplots(2,2,figsize=(10,7),layout="constrained")
ax=axs[0,0]
positions=np.arange(4)
for i,(dom,co) in enumerate(zip(domains,colors)):
    g=r[r.domain==dom]
    for m,mod in enumerate(["rgb","thermal"]):
        b=ax.boxplot(g["phi_"+mod],positions=[i*2+m],widths=.55,patch_artist=True,showfliers=False,medianprops={"color":"black"})
        b["boxes"][0].set_facecolor(co);b["boxes"][0].set_alpha(.6)
ax.axhline(0,color="black",ls=":");ax.set_xticks(positions,["S: RGB","S: T","T: RGB","T: T"]);ax.set_ylabel("Coalition utility contrast");label(ax,"a","Signed modality utility")
ax=axs[0,1]
for dom,co,nm in zip(domains,colors,names):
    g=r[r.domain==dom];ax.scatter(g.measured_competence,g.predicted_competence,s=8,alpha=.35,c=co,label=nm)
ax.plot([0,1],[0,1],color=".45",ls="--");ax.set(xlabel="Measured competence",ylabel="Predicted competence",xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8,frameon=False);label(ax,"b","Competence agreement")
ax=axs[1,0]
for i,(dom,co) in enumerate(zip(domains,colors)):
    g=r[r.domain==dom]
    for m,mod in enumerate(["rgb","thermal"]):
        ax.bar(i*2+m,g["predicted_q_"+mod].mean()*1000,color=co,width=.55)
ax.axhline(0,color="black",lw=1,label="Measured reference = 0");ax.set_xticks(positions,["S: RGB","S: T","T: RGB","T: T"]);ax.set_ylabel("Mean predicted q (×10⁻³)");ax.legend(frameon=False,fontsize=8);label(ax,"c","Reliability magnitude")
ax=axs[1,1]
for dom,co,nm in zip(domains,colors,names):
    g=r[r.domain==dom];ax.hist(g.beta,bins=np.linspace(0,1,21),histtype="step",density=True,color=co,lw=1.7,label=nm)
ax.set(xlabel="Predicted interaction discount β",ylabel="Density");ax.legend(frameon=False,fontsize=8);label(ax,"d","Interaction discount")
save(fig,"Fig_Reliability_Audit")

# Four heatmaps, common signed color scale; average over both severity levels.
fig,axs=plt.subplots(2,2,figsize=(9,7),layout="constrained")
arrays=[]
for dom in domains:
    for col in ["measured_interaction","predicted_interaction"]:
        arrays.append(j[j.domain==dom].pivot_table(index="rgb_family",columns="thermal_family",values=col,aggfunc="mean").to_numpy())
lim=max(np.max(np.abs(a)) for a in arrays)
for k,(ax,a) in enumerate(zip(axs.flat,arrays)):
    im=ax.imshow(a,cmap="RdBu_r",vmin=-lim,vmax=lim)
    for y,x in np.ndindex(a.shape):ax.text(x,y,f"{a[y,x]:.3f}",ha="center",va="center",color="white" if abs(a[y,x])>.65*lim else "black")
    ax.set_xticks(range(3),["T3","T4","T5"]);ax.set_yticks(range(3),["R0","R1","R2"]);ax.set(xlabel="Thermal family",ylabel="RGB family")
    label(ax,chr(97+k),f"{['M3FD','FLIR'][k//2]} — {['measured','predicted'][k%2]}")
fig.colorbar(im,ax=axs,label="Mean normalized factorial contrast",shrink=.8)
save(fig,"Fig_Joint_Interaction")

# Actual ROI feature tensors, pooled channel RMS activation (not spatial reliability).
maps={d:[[],[]] for d in domains}
for n in z.namelist():
    if not n.endswith(".npz"):continue
    base=n.replace("\\","/").split("/")[-1]
    dom=next(d for d in domains if base.startswith(d))
    with np.load(io.BytesIO(z.read(n)),allow_pickle=False) as arr:
        for i,k in enumerate(["rgb_roi","thermal_roi"]):
            f=arr[k];assert f.shape[1:]==(128,7,7) and np.isfinite(f).all()
            maps[dom][i].extend(np.sqrt(np.mean(f.astype(np.float64)**2,axis=1)))
for d in domains:assert len(maps[d][0])==len(r[r.domain==d])
fig,axs=plt.subplots(2,2,figsize=(8,7),layout="constrained")
avgs=[np.mean(maps[d][i],axis=0) for d in domains for i in range(2)]
mx=max(a.max() for a in avgs)
for k,(ax,a) in enumerate(zip(axs.flat,avgs)):
    im=ax.imshow(a,cmap="viridis",vmin=0,vmax=mx)
    ax.set_xticks(range(7),range(1,8));ax.set_yticks(range(7),range(1,8));ax.set(xlabel="RoI column",ylabel="RoI row")
    label(ax,chr(97+k),f"{['M3FD','FLIR'][k//2]} — {['RGB','Thermal'][k%2]}")
fig.colorbar(im,ax=axs,label="Mean channel RMS activation",shrink=.8)
save(fig,"Fig_Spatial_RoI")

# Quantitative calibration metrics, all records retained.
rows=[]
for dom in domains:
    for dataset,kind,x,y in [(s,"single","measured_response","predicted_response"),(j,"joint","measured_interaction","predicted_interaction"),(r,"competence","measured_competence","predicted_competence")]:
        g=dataset[dataset.domain==dom]
        rows.append(dict(domain=dom,quantity=kind,n=len(g),MAE=np.abs(g[x]-g[y]).mean(),RMSE=np.sqrt(np.mean((g[x]-g[y])**2)),Spearman=spearmanr(g[x],g[y]).statistic,mean_measured=g[x].mean(),mean_predicted=g[y].mean()))
pd.DataFrame(rows).to_csv(root/"Calibration_metrics.csv",index=False)
cols=["phi_rgb","phi_thermal","reference_q_rgb","reference_q_thermal","predicted_q_rgb","predicted_q_thermal","gamma","beta","measured_competence","predicted_competence"]
r.groupby("domain")[cols].agg(["min","mean","max"]).to_csv(root/"Reliability_summary.csv")
print(pd.DataFrame(rows).to_string(index=False))
print(r.groupby("domain")[cols].mean().to_string())
print("All reference q zero:",(r[["reference_q_rgb","reference_q_thermal"]]==0).all().all())
print("ROI counts:",{d:len(maps[d][0]) for d in domains})
provenance={
    "diagnostic_archive":str(args.diagnostics),
    "diagnostic_checkpoint":meta["checkpoint"],
    "diagnostic_checkpoint_sha256":meta["checkpoint_sha256"],
    "diagnostic_epoch":meta["epoch"],
    "diagnostic_objects":len(r),
    "reported_excel":str(args.excel),
    "table_1_m3fd_ap50_percent":ap_overall,
    "table_2_m3fd_a0_ap50_percent":ap_ablation,
    "table_2_m3fd_a0_ap50_95_percent":ap5095_ablation,
    "table_ap50_difference_pp":ap_ablation-ap_overall,
    "diagnostic_values_modified":False,
    "interpretation":"Earlier checkpoint diagnostics and later reported Excel metrics are separate. The final checkpoint is unavailable; the figures cannot validate its calibration."
}
(root/"Figure_provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
print("Figures saved:",root.resolve())
if not np.isclose(ap_overall,ap_ablation):
    print(f"WARNING: Table 1 AP50={ap_overall:.2f}% differs from Table 2 A0 AP50={ap_ablation:.2f}%.")
