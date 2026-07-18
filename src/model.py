import torch.nn as nn
from torchvision import models
import torch
import os

class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = models.resnet18(pretrained=True)

        for param in self.model.parameters():
            param.requires_grad = False

        self.model.fc = nn.Sequential(
            nn.Linear(self.model.fc.in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

def load_model(device):
    model = Model()
    checkpoint = torch.load(
        os.path.join("models","checkpoint.pth"),
        map_location=device
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model