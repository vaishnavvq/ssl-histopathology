import numpy as np
import argparse , os , random
import torch 
import pandas as pd
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms , models
from sklearn.metrics import f1_score , accuracy_score ,confusion_matrix
from datasets import TissueDataset

parser = argparse.ArgumentParser()
parser.add_argument("--pct",type=int,default=10)
parser.add_argument("--seed",type=int,default=0)
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--bs", type=int, default=64)
parser.add_argument("--lr", type=float, default=1e-3)
args = parser.parse_args()

root = "data/NCT-CRC-HE-100K"

device = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed( args.seed)


def load_samples(csv_path):
    df = pd.read_csv(csv_path)
    samples = [(os.path.join(root,path),int(label))
                for path,label in zip(df["path"],df["label"])]
    return samples


train_samples = load_samples(f"splits/subset_seed{args.seed}_{args.pct}pct.csv")
val_samples = load_samples(f"splits/val.csv")

print(f"train : {len(train_samples)} images, val: {len(val_samples)} images")

norm = transforms.Normalize([0.5]*3,[0.5]*3)

train_tfm = transforms.Compose([transforms.Resize((96,96)),
                                transforms.RandomHorizontalFlip(),
                                transforms.RandomVerticalFlip(),
                                transforms.ToTensor(),
                                norm ])

val_tfm = transforms.Compose([transforms.Resize((96,96)),
                              transforms.ToTensor(),
                              norm])


train_loader = DataLoader(TissueDataset(train_samples,train_tfm),batch_size=args.bs,
                          shuffle=True, num_workers=4,pin_memory=True)
val_loader = DataLoader(TissueDataset(val_samples,val_tfm),batch_size=256,
                        num_workers=4,pin_memory=True)

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features,9)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
scaler = torch.amp.GradScaler(enabled=(device == "cuda"))


def evaluate():
    model.eval()
    preds,targets =[],[]
    with torch.no_grad():
        for x,y in val_loader:
            x = x.to(device)
            with torch.autocast(device_type=device,enabled=(device=="cuda")):
                out = model(x)
            preds.append(out.argmax(dim =1 ).cpu())
            targets.append(y)
    preds = torch.cat(preds).numpy()        # torch.cat() joins them together
    targets = torch.cat(targets).numpy()   
     # .numpy() converts cpu tensors to numpy array - > right before passing to sklearn

    accs = accuracy_score(targets,preds)
    f1 = f1_score(targets,preds,average="macro")
    cm = confusion_matrix(targets,preds)

    return accs,f1,cm
    

for epoch in range(args.epochs):
    model.train()
    running = 0.0
    for x,y in train_loader:
        x , y = x.to(device) , y.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type=device,enabled=(device == "cuda")):
            loss = criterion(model(x),y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running += loss.item()*x.size(0)

    scheduler.step()
    msg = f"epoch {epoch+1}/{args.epochs}: train loss {running/len(train_samples):.3f}"
    if (epoch + 1) % 5 == 0 or epoch == args.epochs -1:
        acc , f1 ,_ = evaluate()
        msg += f"| val acc {acc:.3f} | val macro-f1 {f1:.3f}"
    print(msg)

acc , f1 , cm = evaluate()
print("\nFinal confusion matrix (rows = true , cols = predicted): \n ",cm)

os.makedirs("results",exist_ok=True)
row = pd.DataFrame([{'method':"scratch_resnet18","pct":args.pct,"seed":args.seed,
                     "epochs":args.epochs,"val_acc":acc,"val_macro_f1":f1}])

path = "results/baselines.csv"
row.to_csv(path,mode="a",header=not os.path.exists(path),index=False)
print(f"saved to {path}")


