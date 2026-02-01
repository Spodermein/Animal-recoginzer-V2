import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import AnimalCNN

# ==================================================
# CONFIG
# ==================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 32
START_EPOCH = 30          # already trained epochs
EXTRA_EPOCHS = 30         # train 30 more (31 → 60)
LR = 1e-4                 # LOWER LR when resuming (very important)

CHECKPOINT_IN = "animal_cnn.pth"          # existing model
CHECKPOINT_OUT = "animal_cnn_epoch60.pth" # final model

print("Device:", DEVICE)

# ==================================================
# DATA
# ==================================================
train_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor()
])

val_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

train_ds = datasets.ImageFolder("../data/train", transform=train_tf)
val_ds   = datasets.ImageFolder("../data/val", transform=val_tf)

train_dl = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_dl = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(f"Classes: {len(train_ds.classes)}")
print(f"Resuming from epoch {START_EPOCH}")

# ==================================================
# MODEL
# ==================================================
model = AnimalCNN(num_classes=len(train_ds.classes)).to(DEVICE)

model.load_state_dict(
    torch.load(CHECKPOINT_IN, map_location=DEVICE)
)

criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ==================================================
# TRAINING LOOP
# ==================================================
for epoch in range(START_EPOCH, START_EPOCH + EXTRA_EPOCHS):
    model.train()
    train_loss = 0

    for x, y in train_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)

        outputs = model(x)
        loss = criterion(outputs, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_dl)

    # ---------------- VALIDATION ----------------
    model.eval()
    val_loss = 0
    top1 = 0
    top5 = 0
    total = 0

    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)

            outputs = model(x)
            val_loss += criterion(outputs, y).item()

            # Top-1
            _, preds = outputs.max(1)
            top1 += (preds == y).sum().item()

            # Top-5
            top5_preds = outputs.topk(5, dim=1).indices
            for i in range(len(y)):
                if y[i] in top5_preds[i]:
                    top5 += 1

            total += y.size(0)

    avg_val_loss = val_loss / len(val_dl)
    top1_acc = top1 / total
    top5_acc = top5 / total

    print(
        f"Epoch {epoch+1} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f} | "
        f"Top-1: {top1_acc*100:.2f}% | "
        f"Top-5: {top5_acc*100:.2f}%"
    )

    # ---------------- SAVE CHECKPOINT ----------------
    if (epoch + 1) % 5 == 0:
        torch.save(
            model.state_dict(),
            f"checkpoint_epoch_{epoch+1}.pth"
        )
        print(f"💾 Saved checkpoint_epoch_{epoch+1}.pth")

# ==================================================
# SAVE FINAL MODEL
# ==================================================
torch.save(model.state_dict(), CHECKPOINT_OUT)
print(f"✅ Training finished. Saved {CHECKPOINT_OUT}")
