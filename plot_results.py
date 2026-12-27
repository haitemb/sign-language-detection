"""Build a local report using only aggregate predictions and epoch metrics."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

def metrics(cm):
    tp=np.diag(cm)
    precision=tp/np.maximum(cm.sum(axis=0),1)
    recall=tp/cm.sum(axis=1)
    f1=2*tp/(cm.sum(axis=0)+cm.sum(axis=1))
    return tp.sum()/cm.sum(),precision,recall,f1

p=argparse.ArgumentParser()
p.add_argument("run",type=Path)
p.add_argument("out",type=Path)
args=p.parse_args()
d,out=args.run,args.out
out.mkdir(parents=True,exist_ok=True)
s=json.loads((d/"results.json").read_text())
labels=json.loads(((Path(__file__).resolve().parent/"model" if d.resolve()==Path(__file__).resolve().parent/"docs" else d)/"label_map.json").read_text())
names=sorted(labels,key=labels.get)
history=np.genfromtxt(d/"history.csv",names=True,delimiter=",")
assert int(np.argmin(history["val_loss"]))+1==s["epoch"]
counts=s["counts"]
cm=np.asarray(s["corrected"])
assert np.array_equal(cm.sum(axis=1),counts["test"])
a1,p1,r1,f1=metrics(cm)
n=cm.sum()
with (out/"per_sign.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["sign","train","validation","test","corrected_correct","precision","recall","f1"])
    for i,name in enumerate(names):
        w.writerow([name,*[counts[k][i] for k in ("train","validation","test")],cm[i,i],*[round(v[i],5) for v in (p1,r1,f1)]])
with (out/"confusion.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["actual / predicted",*names])
    w.writerows([[name,*row] for name,row in zip(names,cm)])

ink="#122d43"
teal="#00786b"
muted="#50677c"
orange="#b74419"
plt.rcParams.update({"text.color":ink,"axes.labelcolor":ink,"xtick.color":muted,"ytick.color":muted,
                     "font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
fig=plt.figure(figsize=(14,9),facecolor="white")
fig.text(.055,.94,"Isolated sign recognition",fontsize=24,weight="bold")
fig.text(.055,.891,f"Single signer   /   {n} held-out clips   /   {cm.trace()} correct   /   {a1:.1%} accuracy   /   {f1.mean():.3f} macro F1",fontsize=13,color=teal)
ax=fig.add_axes([.119,.196,.456,.632])
ax.imshow(cm/cm.sum(axis=1)[:,None],vmin=0,vmax=1,aspect="auto",
          cmap=LinearSegmentedColormap.from_list("sign",["#f3f6f8","#96dace","#006458"]))
ax.set_xticks(range(18),names,rotation=52,ha="right",fontsize=9)
ax.set_yticks(range(18),names,fontsize=9)
ax.tick_params(length=0,pad=6)
ax.set_title("Actual sign by row, prediction by column",loc="left",fontsize=12,pad=12,color=ink,weight="bold")
for sp in ax.spines.values():sp.set_visible(False)
for i,j in zip(*np.nonzero(cm)):
    ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=10,weight="bold",
            color="white" if cm[i,j]/cm[i].sum()>.62 else (orange if i!=j else ink))
for y,key,title in [(.57,"accuracy","Accuracy"),(.205,"loss","Cross-entropy loss")]:
    ax=fig.add_axes([.671,y,.275,.246])
    ax.grid(axis="y",color="#e4ebef")
    ax.set_axisbelow(True)
    epochs=history["epoch"]+1
    ax.plot(epochs,history[key],lw=2,color=ink,label="Train")
    ax.plot(epochs,history["val_"+key],lw=2,color=teal,label="Validation")
    ax.axvline(s["epoch"],lw=1.4,ls="--",color=orange,label="Selected")
    ax.set_title(title,loc="left",fontsize=12,pad=12,color=ink,weight="bold")
    ax.set_xlim(1,len(history))
    if key=="accuracy":
        ax.set_ylim(0,1.035)
        ax.legend(loc="lower right",frameon=False,fontsize=9)
    else:
        ax.set_xlabel("Epoch")
fig.text(.055,.041,"Cell values count clips. Shading shows the fraction of each row. Sessions may overlap across splits.",fontsize=11,color=muted)
fig.savefig(out/"evaluation.png",dpi=150)
plt.close(fig)

errors=sorted([(cm[i,j],names[i],names[j]) for i,j in zip(*np.nonzero(cm)) if i!=j],reverse=True)
print(f"Accuracy {a1:.2%} | Macro F1 {f1.mean():.4f} | {n} test clips")
