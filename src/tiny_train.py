import random 
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
from datasets import scan_folder,TissueDataset


random.seed(0)
torch.manual_seed(0)        # works same as seed  |  does something similar for Pytorchs random operation

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Data : take 2500 random imagees and use 2000 to train and 500 to check
samples , classes = scan_folder("data/NCT-CRC-HE-100K")
subset = random.sample(samples,2500)
train_samples , val_samples = subset[:2000] , subset[2000:]

tfm = transforms.Compose([transforms.Resize((96,96)),transforms.ToTensor()])

ds_train = TissueDataset(train_samples,tfm)
ds_val = TissueDataset(val_samples , tfm )

train_loader = DataLoader(ds_train,batch_size = 32,shuffle = True)
val_loader = DataLoader(ds_val , batch_size = 32)

# 2. Model : ResNet-18 with the last layer changed to 9 outputs

model = models.resnet18(weights = None)
model.fc = nn.Linear(model.fc.in_features,len(classes))
model = model.to(device)

# 3. loss and optimizer 

critierion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3)   # lr is learning rate 


for epoch in range(20):
    model.train()
    running_loss = 0.0
    for images , labels in train_loader:
        images , labels = images.to(device) , labels.to(device)

        # 1. reset gradient
        optimizer.zero_grad()
        # 2. forward pass 
        ouputs = model(images)
        # 3. compute loss
        loss = critierion(ouputs,labels)
        # 4. backward pass
        loss.backward()
        # 5. optimizer step 
        optimizer.step()

        running_loss += loss.item()*images.size(0)

    # validation
    model.eval()
    correct = 0 
    with torch.no_grad():
        for images,labels in val_loader:
            images,labels = images.to(device),labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
    print(f"epoch {epoch+1}: train loss {running_loss/len(train_loader.dataset):.3f}, "
          f"val acc {correct/len(val_loader.dataset):.3f}")
        