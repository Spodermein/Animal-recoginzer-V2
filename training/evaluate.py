import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import AnimalCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32

# transforms (must match validation)
val_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# dataset
val_ds = datasets.ImageFolder("../data/val", transform=val_tf)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# model
model = AnimalCNN(num_classes=len(val_ds.classes)).to(DEVICE)
model.load_state_dict(torch.load("animal_cnn.pth", map_location=DEVICE))
model.eval()

criterion = torch.nn.CrossEntropyLoss()

total_loss = 0
correct_top1 = 0
correct_top5 = 0
total = 0

with torch.no_grad():
    for x, y in val_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)

        outputs = model(x)
        loss = criterion(outputs, y)
        total_loss += loss.item()

        # Top-1
        _, preds = outputs.max(1)
        correct_top1 += (preds == y).sum().item()

        # Top-5
        top5 = outputs.topk(5, dim=1).indices
        correct_top5 += sum(
            y[i].item() in top5[i] for i in range(len(y))
        )

        total += y.size(0)

avg_loss = total_loss / len(val_dl)
top1_acc = correct_top1 / total
top5_acc = correct_top5 / total

print(f"Validation Avg Loss: {avg_loss:.3f}")
print(f"Top-1 Accuracy: {top1_acc*100:.2f}%")
print(f"Top-5 Accuracy: {top5_acc*100:.2f}%")
