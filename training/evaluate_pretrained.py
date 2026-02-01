import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model_pretrained import AnimalResNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_ds = datasets.ImageFolder("../data/val", transform=tf)
val_dl = DataLoader(val_ds, batch_size=32)

model = AnimalResNet(len(val_ds.classes)).to(DEVICE)
model.load_state_dict(torch.load("animal_resnet50.pth", map_location=DEVICE))
model.eval()

top1 = 0
top5 = 0
total = 0

with torch.no_grad():
    for x, y in val_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)

        _, preds = out.max(1)
        top1 += (preds == y).sum().item()

        top5_preds = out.topk(5, dim=1).indices
        for i in range(len(y)):
            if y[i] in top5_preds[i]:
                top5 += 1

        total += y.size(0)

print("Top-1:", top1 / total)
print("Top-5:", top5 / total)
