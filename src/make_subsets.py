import pandas as pd

train = pd.read_csv("splits/train_pool.csv")
val = pd.read_csv("splits/val.csv")

fractions = {1:0.01,5:0.05,10:0.10}
seeds = [0,1,2]

subsets = {}    # (seed, pct) -> DataFrame, kept in memory for the checks below

for seed in seeds:

    # shuffle each class Once for this seed
    shuffled = {
        label:group.sample(frac=1,random_state=seed)
        for label,group in train.groupby("label")
    }

    for pct , frac in fractions.items():
        # take the first k rows of every shuffled class
        parts = [g.head(round(len(g)*frac)) for g in shuffled.values()]
        sub = pd.concat(parts).reset_index(drop=True)

        sub.to_csv(f"splits/subset_seed{seed}_{pct}pct.csv",index=False)
        subsets[(seed,pct)] = sub
        print(f"seed {seed}, {pct}%: {len(sub)} images")

### checks ######


for seed in seeds:
    s1 = set(subsets[(seed,1)]["path"])
    s5 = set(subsets[(seed,5)]["path"])
    s10 = set(subsets[(seed,10)]["path"])

    assert s1 <= s5 <= s10 ,f"seed {seed}: subsets are not nested"
    assert s10 <= set(train["path"]) , f"seed {seed}: subset images outside train pool"
    assert s10.isdisjoint(set(val["path"])) , f"seed {seed}: leakage into validation set"

# different seed should give different labeled samples 
a = set(subsets[(0,1)]["path"])
b = set(subsets[(1,1)]["path"])
print("1% overlap between seed 0 and 1:",round(len(a&b) / len(a),3))

# class proportions of 1% subset vs the train pool

cmp = pd.DataFrame({"train_pool":
                    train["label"].value_counts(normalize=True).sort_index(),
                    "subsets_1pct":
                    subsets[(0,1)]["label"].value_counts(normalize=True).sort_index()}).round(4)
print(cmp)
print("All checks passed")