from torchvision import transforms
from PIL import Image
import torch

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def preprocess_image(file):
    img = Image.open(file).convert("RGB")
    return transform(img).unsqueeze(0)

def predict_topk(model, x, class_names, k=5):
    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)

    values, indices = torch.topk(probs, k)

    return [
        {
            "class": class_names[indices[0][i]],
            "confidence": float(values[0][i])
        }
        for i in range(k)
    ]
