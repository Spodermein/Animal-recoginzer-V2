import torch
import torch.nn as nn
from torchvision import models

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class AnimalResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.model = models.resnet50(weights=None)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)

def load_model(class_names):
    model = AnimalResNet(num_classes=len(class_names))
    model.load_state_dict(
        torch.load("animal_cnn.pth", map_location=DEVICE)
    )
    model.to(DEVICE)
    model.eval()
    return model
