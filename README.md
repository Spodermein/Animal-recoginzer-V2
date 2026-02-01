Animal Image Classification Web App

A full-stack AI application that classifies 90 animal species from an uploaded image.
The project combines deep learning, model evaluation, and web deployment into an end-to-end system.

Features

Upload an image and receive:

Top-1 prediction with confidence
Top-5 predictions for ambiguity handling

Two trained models:

CNN trained from scratch
Pretrained ResNet-50 using transfer learning

REST API built with FastAPI
Interactive React frontend
Real-time inference

Models & Results
Model Comparison
Model	Training Approach	Top-1 Accuracy	Top-5 Accuracy
Custom CNN	From scratch	53.6%	79.3%
ResNet-50	Transfer learning	95.0%	99.5%

Dataset:

90 animal classes
Real-world images with varying backgrounds and lighting

Why two models?

The project intentionally trains a model from scratch first to understand:
- feature learning
- convergence behavior
- limitations of architecture and data

A pretrained model is then used to achieve production-level accuracy, reflecting real-world ML workflows.

Architecture Overview
Image Upload (React)
        ↓
FastAPI Backend (/predict)
        ↓
PyTorch Model (ResNet-50)
        ↓
JSON Response (Top-1 & Top-5)
        ↓
Frontend Display

Tech Stack

Machine Learning
PyTorch
Torchvision
Transfer Learning (ResNet-50)
Top-1 / Top-5 Evaluation

Backend

FastAPI
Uvicorn
Python
REST API

Frontend

React
Vite
JavaScript

CSS

Project Structure
animal-classifier/
├── data/                 # Dataset (not included)
├── training/             # Model training & evaluation
│   ├── model.py
│   ├── model_pretrained.py
│   ├── train.py
│   ├── train_resume.py
│   ├── train_pretrained.py
│   └── evaluate.py
├── backend/              # FastAPI inference server
│   ├── main.py
│   ├── model.py
│   ├── utils.py
│   └── animal_cnn.pth
├── frontend/             # React frontend
└── README.md

▶How to Run Locally
Backend
cd backend
python -m uvicorn main:app --reload

Swagger UI:

http://127.0.0.1:8000/docs

Frontend
cd frontend
npm install
npm run dev

App runs at:

http://localhost:5173


Notes on Confidence Scores

Because the model predicts across 90 visually similar classes, probabilities are naturally spread across multiple candidates.
This is why Top-5 predictions are included — a common practice in real-world image classification systems.

Dataset

Source: Kaggle (90 animal classes)

Images are not included in this repository due to size

Expected directory format:

data/
├── train/
│   ├── cat/
│   ├── dog/
│   └── ...
└── val/

Key Learnings

Training from scratch builds strong intuition for model behavior
Transfer learning dramatically improves performance with less training time
Validation metrics matter more than training loss
End-to-end deployment is as important as model accuracy

Future Improvements

Grad-CAM visualization for explainability
Dockerized deployment
User feedback loop for predictions
Model confidence calibration

Author

Built as an end-to-end machine learning and full-stack project to demonstrate practical AI development, from data and modeling to deployment and UI.