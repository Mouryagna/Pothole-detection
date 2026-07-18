from fastapi import FastAPI,UploadFile,File
import torch
from PIL import Image
from src.model import load_model
from src.predict_model import ImagePrediction
from src.data_transformation import DataTransformation

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=load_model(device)
transform=DataTransformation.test_data_transform()
image_prediction=ImagePrediction(model=model,transform=transform,device=device)
app=FastAPI()

@app.get('/')
def home():
    return "Welcome to Road Pothole Prediction"
@app.post('/predict')
async def predict(file: UploadFile=File(...)):
    img=Image.open(file.file).convert("RGB")
    response=image_prediction.predict_image(img)

    return response
