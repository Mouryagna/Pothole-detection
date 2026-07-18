import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.transforms import transforms
import os

class DataTransformation:
    def __init__(self,path,batch_size=32):
        self.path=path
        self.batch_size=batch_size

    @staticmethod
    def train_data_transform():
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        return train_transform

    @staticmethod
    def test_data_transform():
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        return test_transform
    def load_data(self):

        train_loader = torchvision.datasets.ImageFolder(root=os.path.join(self.path,"train"), transform=self.train_data_transform())
        test_loader = torchvision.datasets.ImageFolder(root=os.path.join(self.path,"test"), transform=self.test_data_transform())

        train_dataset = DataLoader(train_loader, batch_size=self.batch_size, shuffle=True)
        test_dataset = DataLoader(test_loader, batch_size=self.batch_size, shuffle=False)

        return train_dataset,test_dataset
