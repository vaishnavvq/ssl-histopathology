#### i just copied this code , i didn't read this yet - > 
# read and understand the code and write it in the day 9 .
# day 9 is empty so add that to in that include logs/scratch.log and rn_scratch.sh
# incldue this code also include the result of baseline . 
# include baseline_curve.png and baslines_summary... in results folder


# now the code 

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/baselines.csv")
cols = ["val_acc", "val_macro_f1", "ext_acc", "ext_macro_f1"]

summary = df.groupby(["method", "pct"])[cols].agg(["mean", "std"]).round(3)
print(summary)
summary.to_csv("results/baselines_summary.csv")

fig, ax = plt.subplots(figsize=(6, 4))
for col, label in [("val_macro_f1", "Internal"), ("ext_macro_f1", "External")]:
    s = df.groupby("pct")[col].agg(["mean", "std"])
    ax.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", capsize=3, label=label)
ax.set_xscale("log")
ax.minorticks_off()
ax.set_xticks([1, 5, 10, 100])
ax.set_xticklabels(["1%", "5%", "10%", "100%"])
ax.set_xlabel("Labeled data")
ax.set_ylabel("Macro-F1")
ax.set_title("ResNet-18 from scratch")
ax.legend()
plt.tight_layout()
plt.savefig("results/figures/baseline_curve.png", dpi=150)
plt.show()