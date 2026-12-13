#!/usr/bin/env python3
"""
Simple experiment comparing a hierarchical latent model with a baseline MLP auto‑encoder.
Results are written to `results.txt` in the current directory.
"""
import torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, transforms
import os

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
trainset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
dataloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)

# ---------- Models ----------
class MetaEncoder(nn.Module):
    def __init__(self,input_dim=3072,latent_dim=256):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim,512),nn.ReLU(),nn.Linear(512,latent_dim))
    def forward(self,x):return self.fc(x)

class MetaDecoder(nn.Module):
    def __init__(self,latent_dim=256,input_dim=3072):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim,512),nn.ReLU(),nn.Linear(512,input_dim))
    def forward(self,z):return self.fc(z)

class ConceptGate(nn.Module):
    def __init__(self,latent_dim=256,subdim=32):
        super().__init__()
        self.fc = nn.Linear(latent_dim,subdim)
    def forward(self,z):
        return self.fc(z)  # (batch, subdim)

class SmallConcept(nn.Module):
    def __init__(self,subdim=32,outdim=256):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(subdim,64),nn.ReLU(),nn.Linear(64,outdim))
    def forward(self,x):return self.fc(x)

class HierarchicalModel(nn.Module):
    def __init__(self,input_dim=3072,latent_dim=256,subdim=32):
        super().__init__()
        self.meta_enc = MetaEncoder(input_dim,latent_dim)
        self.meta_dec = MetaDecoder(latent_dim,input_dim)
        self.gate   = ConceptGate(latent_dim,subdim)
        self.concept_nets = nn.ModuleList([SmallConcept(subdim,256) for _ in range(5)])
    def forward(self,x):
        z=self.meta_enc(x)
        subvecs=self.gate(z)
        # Each concept module receives the same subvector
        recon_parts=[net(subvecs) for net in self.concept_nets]
        z_hat=torch.sum(torch.stack(recon_parts),dim=0)
        out=self.meta_dec(z_hat)
        return out,z,z_hat

class MLPAutoEncoder(nn.Module):
    def __init__(self,input_dim=3072,hidden_dim=512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,256))
        self.decoder = nn.Sequential(
            nn.Linear(256,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,input_dim))
    def forward(self,x):return self.decoder(self.encoder(x))

# ---------- Training ----------
def train(model,dataloader,epochs=2,lr=1e-4,name=""):
    opt=optim.AdamW(model.parameters(),lr=lr)
    loss_fn=nn.MSELoss()
    for epoch in range(epochs):
        model.train();total_loss=0
        for data,_ in dataloader:
            data=data.view(data.size(0),-1).to(device)
            if isinstance(model,HierarchicalModel):
                out,z_hat,_=model(data)
                loss=loss_fn(out,data)+0.1*loss_fn(z_hat,data)
            else:
                out=model(data);loss=loss_fn(out,data)
            opt.zero_grad();loss.backward();opt.step()
            total_loss+=loss.item()
        avg=total_loss/len(dataloader)
        print(f"{name} Epoch {epoch+1}/{epochs} Loss: {avg:.4f}")
        with open("results.txt","a") as f:
            f.write(f"{name} Epoch {epoch+1}/{epochs} Loss: {avg:.4f}\n")

# Instantiate and train
hier_model=HierarchicalModel().to(device)
baseline=MLPAutoEncoder().to(device)
print("Training hierarchical model...")
train(hier_model,dataloader,epochs=2,lr=1e-4,name="Hier")
print("\nTraining baseline MLP autoencoder...\n")
train(baseline,dataloader,epochs=2,lr=1e-4,name="Baseline")

# Keep terminal open for a bit
import time;time.sleep(3)
