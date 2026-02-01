import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model_pretrained import AnimalResNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 32
EPOCHS = 8
LR = 1e-4   # fine-tuning LR

# ================== TRANSFORMS ==================
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ================== DATA ==================
train_ds = datasets.ImageFolder("../data/train", transform=train_tf)
val_ds   = datasets.ImageFolder("../data/val", transform=val_tf)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

print("Classes:", len(train_ds.classes))

# ================== MODEL ==================
model = AnimalResNet(len(train_ds.classes)).to(DEVICE)

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ================== TRAIN ==================
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0

    for x, y in train_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)

        out = model(x)
        loss = criterion(out, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    avg_train = train_loss / len(train_dl)

    # ---------- VALIDATION ----------
    model.eval()
    val_loss = 0
    top1 = 0
    top5 = 0
    total = 0

    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)

            out = model(x)
            val_loss += criterion(out, y).item()

            _, preds = out.max(1)
            top1 += (preds == y).sum().item()

            top5_preds = out.topk(5, dim=1).indices
            for i in range(len(y)):
                if y[i] in top5_preds[i]:
                    top5 += 1

            total += y.size(0)

    print(
        f"Epoch {epoch+1} | "
        f"Train Loss {avg_train:.3f} | "
        f"Val Loss {val_loss/len(val_dl):.3f} | "
        f"Top-1 {top1/total*100:.2f}% | "
        f"Top-5 {top5/total*100:.2f}%"
    )

torch.save(model.state_dict(), "animal_resnet50.pth")
print("✅ Saved animal_resnet50.pth")
