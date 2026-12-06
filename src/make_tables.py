import pandas as pd 
import matplotlib.pyplot as plt

COLS = ["method","pct","seed","epochs","val_acc","val_macro_f1","ext_macro_f1"]

df = pd.read_csv("results/baselines.csv")

if "method" not in df.columns:
    df = pd.read_csv("results/baseline.csv",names = COLS)

print(df.groupby(["method","pct"]).size().unstack(),"\n")

metrics = ["val_acc","val_macro_f1","ext_acc","ext_macro_f1"]
summary = df.groupby(["method", "pct"])[metrics].agg(["mean", "std"]).round(3)
print(summary)
summary.to_csv("results/baselines_summary.csv")

# mean +- std
def fmt(g,col):
    return f"{g[col].mean():.3f} +- {g[col].std():.3f}"

rows = []
for (method,pct) , g in df.groupby(["method","pct"]):
    # print(g)
    rows.append({"method":method,"label%":pct,"internal macro_f1":fmt(g,"val_macro_f1"),
                    "external macro-f1":fmt(g,"ext_macro_f1")})
table = pd.DataFrame(rows)
print("\n",table.to_string(index=False))
table.to_csv("results/macro_f1_table.csv",index=False)

# plot 

labels = {"scratch_resnet18":"ResNet-18 scratch",
          "imagenet_resnet18":"ResNet-18 ImageNet"}

fig,axes = plt.subplots(1,2,figsize=(10,4),sharey=True)

for ax,col,title in [(axes[0],"val_macro_f1","Internal validataion"),
                     (axes[1],"ext_macro_f1","External (CRC-VAL-HE-7K)")]:
    for method,g in df.groupby("method"):
        s = g.groupby("pct")[col].agg(["mean","std"])
        ax.errorbar(s.index,s["mean"],yerr=s["std"],marker="o",
                    capsize=3,label=labels.get(method,method))

    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([1,5,10,100])
    ax.set_xticklabels(["1%","5%","10%","100%"])
    ax.set_xlabel("Labeled data")
    ax.set_title(title)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Macro-F1")
axes[0].legend()
plt.tight_layout()
plt.savefig("results/figures/baseline_curve.png")
print("\nsaved results/figures/baseline_curve.png")
