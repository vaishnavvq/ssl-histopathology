import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


def scan_folder(root):
    """Return (samples, classes). samples = list of (image_path, label)."""
    classes = sorted(os.listdir(root))
    class_to_idx = {name: i for i, name in enumerate(classes)}
    samples = []
    for name in classes:
        class_dir = os.path.join(root, name)
        for fname in sorted(os.listdir(class_dir)):
            samples.append((os.path.join(class_dir, fname), class_to_idx[name]))
    return samples, classes


class TissueDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


if __name__ == "__main__":
    samples, classes = scan_folder("data/NCT-CRC-HE-100K")
    tfm = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])
    ds = TissueDataset(samples, transform=tfm)

    loader = DataLoader(ds, batch_size=32, shuffle=True)
    images, labels = next(iter(loader))
    print(images.shape, labels.shape)   # expect [32, 3, 96, 96] and [32]