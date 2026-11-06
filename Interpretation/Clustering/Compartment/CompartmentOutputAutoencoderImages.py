import torch
from torch import nn, optim
from torch.utils.data import TensorDataset
import matplotlib.pyplot as plt
import os
import copy
from PIL import Image
import numpy as np
import torchvision.transforms.functional as TF
import matplotlib as mpl

probeActivations = []
channels = []
labels = []

activationMapDir = "../Compartment/ActivationMaps/"
channelNum = 3

imgAverages = []
for p in range(1,channelNum+1):
    probeImgAvgs = []
    print("Loading Images for Probe: ",p)
    probeDir = activationMapDir+"/probe_"+str(p)+"/"
    for f in os.listdir(probeDir):
        layer = probeDir + f
        if(os.path.isdir(layer) and f!="9"):
            for pic in os.listdir(layer):

                img = copy.deepcopy(Image.open(layer +"/"+pic).convert("L"))
                
                newSize = (512,288)
                img = img.resize(newSize)
                imgArray = np.asarray(img)/255.0

                imgAvg = np.mean(imgArray)
                probeImgAvgs.append(imgAvg)

                probeActivations.append(imgArray)
                if(p==1): #only need to grab labels once
                    labels.append([int(f), int(str(pic).split('.')[0].split("_")[1])]) 
    imgAverages.append(probeImgAvgs)

    channels.append(torch.Tensor(np.asarray(probeActivations)))
    probeActivations = []

#print(len(imgAverages))
labelsNew =[]
for i,l in enumerate(labels):
    for p in range(0,channelNum):
        l.append(imgAverages[p][i])
    labelsNew.append(l)

#print(labelsNew)
labels = torch.Tensor(labelsNew)

#print(labels.shape)

activations = torch.stack(channels, dim = 1)
#print(activations.shape)
#print(len(labels))

activationsDataset = TensorDataset(activations, labels)

loader = torch.utils.data.DataLoader(dataset=activationsDataset, batch_size=32, shuffle=True)
embeddings = []

class CAE(nn.Module):
    def __init__(self):
        super(CAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(channelNum,16, kernel_size=3, padding="same"),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16,32, kernel_size=3, padding="same"),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64, kernel_size=3, padding="same"),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(64,32, kernel_size=2, stride=2),
            nn.Conv2d(32, 32, kernel_size=3, padding="same"),

            nn.ConvTranspose2d(32,16, kernel_size=2, stride=2),
            nn.Conv2d(16, 16, kernel_size=3, padding="same"),
           
            nn.ConvTranspose2d(16,channelNum, kernel_size=2, stride=2),
            nn.Conv2d(channelNum, channelNum, kernel_size=3, padding="same"),
            nn.Sigmoid()
        )

        self.bottleneck1 = nn.Sequential(
            nn.Flatten(),
            #nn.Linear(16384,128)
            nn.Linear(147456,128)
        )

        self.bottleneck2 = nn.Sequential(
            #nn.Linear(128, 16384)
            nn.Linear(128, 147456)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        encoded = self.bottleneck1(encoded)
        encoded = self.bottleneck2(encoded)
        encoded = encoded.view(-1,64, 36,64)
        decoded = self.decoder(encoded)
        return decoded

model = CAE()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

bestModel = torch.load("Compartment/Models/mostRecentModel.pt")
model.load_state_dict(bestModel)
model.eval()

with torch.no_grad():
    dataiter = iter(loader)
    images, _ = next(dataiter)
    images = images.view(-1, channelNum, 288, 512).to(device)
    reconstructed = model(images)



mpl.use("agg")
colorMap = mpl.cm.get_cmap('viridis')

fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(4, 6))

os.makedirs('Compartment/AutoencoderOutputs', exist_ok=True)
for example in range(15):
    for i in range(3):

        actual = Image.fromarray(np.uint8(colorMap(images[example][i].squeeze().cpu().detach().numpy().reshape(288, 512))*255)).convert("RGB")
        actual.save("Compartment/AutoencoderOutputs/actual_"+str(example)+"_"+str(i)+ ".png")

        reconstructedImg = Image.fromarray(np.uint8(colorMap(reconstructed[example][i].squeeze().cpu().detach().numpy().reshape(288, 512))*255)).convert("RGB")
        reconstructedImg.save("Compartment/AutoencoderOutputs/reconstructed_"+str(example)+"_"+str(i)+ ".png")

        axes[i, 0].imshow(images[example][i].cpu().detach().numpy().reshape(288, 512), cmap="viridis")
        axes[i, 1].imshow(reconstructed[example][i].cpu().detach().numpy().reshape(288, 512), cmap="viridis")
        axes[i, 0].axis('off')
        axes[i, 1].axis('off')

    fig.tight_layout()
    plt.savefig('Compartment/AutoencoderOutputs/autoencoderOutputs_'+str(example) +'.png')