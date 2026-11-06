import torch
from torch import nn, optim
from torch.utils.data import TensorDataset
import matplotlib.pyplot as plt
import os
import copy
from PIL import Image
import numpy as np

probeActivations = []
channels = []
labels = []

activationMapDir = "../../Visualizations/Compartment/ActivationMaps/"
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

print(imgAverages)
print(len(imgAverages))
labelsNew =[]
for i,l in enumerate(labels):
    for p in range(0,channelNum):
        l.append(imgAverages[p][i])
    labelsNew.append(l)

print(labelsNew)
labels = torch.Tensor(labelsNew)

print(labels.shape)

activations = torch.stack(channels, dim = 1)
print(activations.shape)
print(len(labels))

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
        #print("1",encoded.shape)
        encoded = self.bottleneck1(encoded)
        embeddings.append(encoded)
        #print("2",encoded.shape)
        encoded = self.bottleneck2(encoded)
        #print("3", encoded.shape)
        encoded = encoded.view(-1,64, 36,64)
        #print("4", encoded.shape)
        decoded = self.decoder(encoded)
        return decoded


model = CAE()
#loss_function = nn.MSELoss()
loss_function = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0007, weight_decay=1e-8)

epochs = 200
outputs = []
losses = []

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

bestLoss = 0.5

for epoch in range(epochs):
    for images, _ in loader:
        #print(images.shape)
        images = images.view(-1, channelNum, 288,512).to(device)
        #print(images.shape)
        reconstructed = model(images)
        loss = loss_function(reconstructed, images)

        if(loss < bestLoss):
            bestModel = model.state_dict()
            bestLoss = loss
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
    
    outputs.append((epoch, images, reconstructed))
    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")

plt.style.use('fivethirtyeight')
plt.figure(figsize=(8, 5))
plt.plot(losses, label='Loss')
plt.xlabel('Iterations')
plt.ylabel('Loss')
plt.legend()
#plt.show()

print("Best Loss:", bestLoss)
os.makedirs("./Models", exist_ok=True)
torch.save(bestModel, "./Models/mostRecentModel.pt")

model.load_state_dict(bestModel)

model.eval()
with torch.no_grad():
    dataiter = iter(loader)
    images, _ = next(dataiter)
    images = images.view(-1, channelNum, 288,512).to(device)

    reconstructed = model(images)

    #grabbing latent reps
    embeddings = []
    embeddingLabels = []
    for images2, batchLabels in loader:
        images2 = images2.view(-1, channelNum, 288,512).to(device)
        output = model(images2)
        embeddingLabels.append(batchLabels)

print(len(embeddings), len(embeddingLabels))
#print(embeddingLabels[0:10])

fig, axes = plt.subplots(nrows=6, ncols=10, figsize=(10, 30))
for i in range(10):
    axes[0, i].imshow(images[i][0].cpu().detach().numpy().reshape(288,512), cmap='viridis')
    axes[0, i].axis('off')

    axes[1, i].imshow(images[i][1].cpu().detach().numpy().reshape(288,512), cmap='viridis')
    axes[1, i].axis('off')

    axes[2, i].imshow(images[i][2].cpu().detach().numpy().reshape(288,512), cmap='viridis')
    axes[2, i].axis('off')

    axes[3, i].imshow(reconstructed[i][0].cpu().detach().numpy().reshape(288,512), cmap='viridis')
    axes[3, i].axis('off')

    axes[4, i].imshow(reconstructed[i][1].cpu().detach().numpy().reshape(288,512), cmap='viridis')
    axes[4, i].axis('off')

    axes[5, i].imshow(reconstructed[i][2].cpu().detach().numpy().reshape(288,512), cmap='viridis')
    axes[5, i].axis('off')


plt.savefig('activations_ae_128x3.png')
os.makedirs("embeddings", exist_ok=True)

for n,b in enumerate(embeddings):
    if(n<2):
        for i,l in enumerate(b):
            #l = nn.functional.normalize(l, dim=0)
            arr = l.cpu().detach().numpy().reshape(8,16)

            #probably should do min max over the whole of the batch/or all batches
            #not just the single latent rep
            arr = np.interp(arr, (arr.min(), arr.max()),(0,255))
            im = Image.fromarray(arr)
            im = im.convert("L")
            im.save("Compartment/embeddings/"+str(n)+"-"+str(i)+".png")


embeddingsFile = open("embeddings.csv", "w")

c = 0 

#print(len(embeddings))
#print(embeddings[0].shape)

embeddingsFile.write("Layer,Filter_ID,P1_score,P2_score,P3_score,")
for i in range(127):
    embeddingsFile.write("dim_"+str(i)+",")
embeddingsFile.write("dim_127\n")

for n,b in enumerate(embeddings):
    for i,l in enumerate(b): 
        embeddingsFile.write(str(embeddingLabels[n][i][0].item())+","+(str(int(embeddingLabels[n][i][0].item()))+"_"+str(int(embeddingLabels[n][i][1].item())))+",")
        embeddingsFile.write(str(embeddingLabels[n][i][2].item())+","+str(embeddingLabels[n][i][3].item())+","+str(embeddingLabels[n][i][4].item())+",")
        arr = l.cpu().detach().numpy()
        for m,v in enumerate(arr):
            if(m<len(arr)-1):
                embeddingsFile.write(str(v)+",")
            else:
                embeddingsFile.write(str(v))
        c = c+1
        embeddingsFile.write("\n")
 
embeddingsFile.close()