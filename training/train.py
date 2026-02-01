import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import AnimalCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 30
BATCH_SIZE = 32
LR = 1e-3

# transforms
train_tf = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.RandomCrop(128),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.ToTensor()
])

val_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# datasets
train_ds = datasets.ImageFolder("../data/train", transform=train_tf)
val_ds   = datasets.ImageFolder("../data/val", transform=val_tf)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl   = DataLoader(val_ds, batch_size=BATCH_SIZE)

print(f"Classes: {len(train_ds.classes)}")

# model
model = AnimalCNN(num_classes=len(train_ds.classes)).to(DEVICE)

criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# training loop
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for x, y in train_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)

        preds = model(x)
        loss = criterion(preds, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.4f}")

# save model
torch.save(model.state_dict(), "animal_cnn.pth")
print("✅ Model saved as animal_cnn.pth")
