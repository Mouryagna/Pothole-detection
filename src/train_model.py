import torch
import torchvision
import torch.nn as nn
from src.data_transformation import DataTransformation
from src.model import Model
import os

class ModelTrainer:
    def __init__(self,model,criterion,optimizer,device,test_dataset,train_dataset,epochs=25):
        self.model=model
        self.epochs=epochs
        self.device=device
        self.criterion=criterion
        self.optimizer=optimizer
        self.train_dataset=train_dataset
        self.test_dataset=test_dataset

    def train(self):
        self.model=self.model.to(self.device)
        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0

            for images, labels in self.train_dataset:
                images, labels = images.to(self.device), labels.to(self.device).float().unsqueeze(1)

                self.optimizer.zero_grad()

                output = self.model(images)

                loss = self.criterion(output, labels)

                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()
            avg_loss = total_loss / len(self.train_dataset)
            print(f"Epoch {epoch + 1}, Loss: {avg_loss}")

        torch.save({
            "epoch": self.epochs,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, os.path.join("models","checkpoint.pth"))

    def test(self):
        self.model.eval()
        correct_train = 0
        total_train = 0
        train_loss = 0

        with torch.no_grad():
            for images, labels in self.train_dataset:
                images, labels = images.to(self.device), labels.to(self.device).float().unsqueeze(1)
                output = self.model(images)
                loss = self.criterion(output, labels)
                train_loss += loss.item()

                predict = (output > 0.5).float()
                correct_train += (predict == labels).sum().item()
                total_train += labels.size(0)

        print(f"Train Loss: {train_loss / len(self.train_dataset):.4f}")
        print(f"Train Accuracy: {correct_train / total_train:.4f}")

        correct_test = 0
        total_test = 0
        test_loss = 0

        with torch.no_grad():
            for images, labels in self.test_dataset:
                images, labels = images.to(self.device), labels.to(self.device).float().unsqueeze(1)
                output = self.model(images)
                loss = self.criterion(output, labels)
                test_loss += loss.item()

                predict = (output > 0.5).float()
                correct_test += (predict == labels).sum().item()
                total_test += labels.size(0)

        print(f"Test Loss: {test_loss / len(self.test_dataset):.4f}")
        print(f"Test Accuracy: {correct_test / total_test:.4f}")

if __name__ == "__main__":
    learning_rate = 0.0001
    epochs = 25

    path=os.path.join("dataset")

    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset, test_dataset = DataTransformation(path).load_data()

    model=Model()
    criterion=nn.BCELoss()
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate,weight_decay=1e-4)

    model_train=ModelTrainer(model=model,criterion=criterion,device=device,epochs=epochs,optimizer=optimizer,train_dataset=train_dataset,test_dataset=test_dataset)

    model_train.train()
    model_train.test()
    os.makedirs("models", exist_ok=True)