"""Generate the three-panel scientific overview from archived results."""
import argparse
from pathlib import Path
from .audit import verify, KEYS

def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    d = verify()
    plt.rcParams.update({"font.size":11, "axes.titlesize":13, "axes.labelsize":11})
    colors=["#9a9a9a","#bc8734","#167d6b"]
    fig,ax=plt.subplots(1,3,figsize=(13.2,4.0),layout="constrained",
                         gridspec_kw={"width_ratios":[1.1,1,1.35]})
    a=ax[0]
    values=[d["initial_mae_pp"],d["matched_random_mae_pp"],d["adaptive_mae_pp"]]
    bars=a.bar([0,1,2],values,color=colors,width=.65)
    a.bar_label(bars,fmt="%.3f",padding=4)
    a.set_xticks([0,1,2],["Initial\n1.000×","Random\n1.259×","Adaptive\n1.259×"])
    a.set_ylim(0,7.8);a.set_ylabel("ROI-balanced MAE (pp)")
    a.set_title("Measurement accuracy")
    a.grid(axis="y",alpha=.25);a.set_axisbelow(True)
    matrix=d["matrices"]["benefit_any_positive"]
    counts=[matrix[k]["n"] for k in KEYS]
    a=ax[1]; mat=[counts[:2],counts[2:]]
    a.imshow(mat,cmap=LinearSegmentedColormap.from_list("teal",["#eef6f4","#167d6b"]),vmin=0,vmax=60)
    for i in range(2):
        for j in range(2):
            a.text(j,i,str(mat[i][j]),ha="center",va="center",fontsize=23,
                   color="white" if mat[i][j]>40 else "#222")
    a.set_xticks([0,1],["Improves","Worsens"]);a.set_yticks([0,1],["Acquire","Skip"])
    a.set_xlabel("Actual benefit (hindsight)");a.set_title("Acquisition decisions")
    a.tick_params(length=0)
    a=ax[2]; values=[matrix[k]["mean_signed_gain_pp"] for k in KEYS]
    bars=a.barh(range(4),values,color=["#167d6b","#bc8734","#77ad9e","#d6ab66"],height=.65)
    a.axvline(0,color="#333",lw=.8);a.set_yticks(range(4),["Selected benefit","Selected harm","Missed benefit","Avoided harm"])
    a.invert_yaxis();a.set_xlim(-4.3,10.2)
    for bar,v in zip(bars,values):
        a.text(v+(.15 if v>=0 else -.15),bar.get_y()+bar.get_height()/2,f"{v:+.2f}",
               ha="left" if v>=0 else "right",va="center")
    a.set_xlabel("Mean potential error reduction (pp)");a.set_title("Magnitude of benefit")
    a.grid(axis="x",alpha=.25);a.set_axisbelow(True)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=180);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("reproduced_overview.png"))
    plot(p.parse_args().out)

if __name__=="__main__":
    main()
