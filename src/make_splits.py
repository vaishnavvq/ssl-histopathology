import os
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from datasets import scan_folder

root = "data/NCT-CRC-HE-100K"
os.makedirs("splits", exist_ok=True)

samples, classes = scan_folder(root)

# relative paths, so the CSVs work on any machine
df = pd.DataFrame({
    "path": [os.path.relpath(p, root) for p, _ in samples],
    "label": [l for _, l in samples],
})

# random_state : same as seed
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)   
train_idx, val_idx = next(splitter.split(df["path"], df["label"]))

train_df = df.iloc[train_idx]
val_df = df.iloc[val_idx]


 # to_csv is a pandas method to send dataframe to csv file
train_df.to_csv("splits/train_pool.csv", index=False) 
val_df.to_csv("splits/val.csv", index=False)

# checks
print("total:", len(df), "| train:", len(train_df), "| val:", len(val_df))
print("overlap:", len(set(train_df["path"]) & set(val_df["path"])))   # must be 0
print(pd.DataFrame({
    "train": train_df["label"].value_counts(normalize=True).sort_index(),
    "val": val_df["label"].value_counts(normalize=True).sort_index(),
}).round(4))