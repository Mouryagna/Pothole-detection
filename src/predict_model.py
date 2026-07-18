import torch

class ImagePrediction:
    def __init__(self,model,transform,device):
        self.model=model
        self.transform=transform
        self.device=device

    def predict_image(self,img):
        img_t=self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output=self.model(img_t)
            prob=output.item()
            pred="Pothole" if prob > 0.5 else "Plain"
            confidence = prob if pred == "Pothole" else 1 - prob

        return {
            "prediction":pred,
            "confidence": f"{confidence:.2%}"
        }