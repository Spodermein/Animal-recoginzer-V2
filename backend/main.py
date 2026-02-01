from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
from torchvision.datasets import ImageFolder

from model import load_model
from utils import preprocess_image, predict_topk

app = FastAPI()

# allow frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# load class names from dataset
dataset = ImageFolder("../data/train")
class_names = dataset.classes

model = load_model(class_names)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    x = preprocess_image(file.file).to(DEVICE)

    results = predict_topk(model, x, class_names, k=5)

    return {
        "top1": results[0],
        "top5": results
    }
