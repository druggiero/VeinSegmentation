import torch
from Dataset import SegmentationDataset 
from torch.utils.data import DataLoader
from Network import VeinSegmentationUNet
import matplotlib.pyplot as plt
from torchvision import transforms
import math
from copy import deepcopy
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
from Train import *
import time

import gc

def main():
    gc.collect()
    torch.cuda.empty_cache()

    datasetFull = SegmentationDataset(rootDirectory = "VeinImages/PatchSet")

    validationPercentage = 0.1
    validationSize = math.floor(len(datasetFull)*validationPercentage)
    trainSet, validationSet = torch.utils.data.random_split(datasetFull,[len(datasetFull)-validationSize, validationSize])

    print("Training Set size: ", len(trainSet))
    print("Validation Set size: ", len(validationSet))

    #The transformation/augmentation thing once you have randomly split your dataset into subsets is freakin awkward. But some good solutions here:
    #https://stackoverflow.com/questions/51782021/how-to-use-different-data-augmentation-for-subsets-in-pytorch
    trainSet.dataset = deepcopy(datasetFull) #make copy
    trainSet.dataset.isTrainingSet = True

    '''
    subSetSize = 600
    randInds = list(range(0,subSetSize ))
    randIndsV = list(range(0,int(subSetSize/4)))
    trainSubset = torch.utils.data.Subset(trainSet, randInds)
    validationSubset = torch.utils.data.Subset(validationSet, randIndsV)
    '''
    trainSubset = trainSet
    validationSubset = validationSet

    
    print("Training SubSet size: ", len(trainSubset))
    print("Validation SubSet size: ", len(validationSubset))

    trainingDataLoader = DataLoader(trainSubset, batch_size=5, shuffle=True)
    validationDataLoader = DataLoader(validationSubset, batch_size=5, shuffle=True)


    #Some code to output examples from training and validation set.
    ''' 
    st, mt = trainSet.__getitem__(2)
    outputImgPair(st,mt, "datasetOverwriteExampleTrain.png")
    sv, mv = validationSet.__getitem__(0)
    outputImgPair(sv, mv, "datasetOverwriteExampleValidation.png")

    img = TF.to_pil_image(mt)
    img = labelsToColorMask(img)
    img.save("outputImages/ExampleTrainMask.png")
    '''
  
    print("FINDING GPU")
    print("----------------------")
    print("Currently running CUDA Version: ", torch.version.cuda)
    #pointing to our GPU if available
    print("Device Count: ", torch.cuda.device_count())
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("Running on GPU. Device: ", device)
    else:
        device = torch.device("cpu")
        print("Running on CPU. Device: ", device)
        
    #device = torch.device("cpu")
    veinNet = VeinSegmentationUNet().to(device)


    #Remember: [BxCxHxW]
    #[Batch, Channel, Height, Width]

    torch.set_grad_enabled(False) #turn gradient off. just for testing purposes
    #Here we are passing through some dummy data to make sure the sizes check out ok.

    '''
    dummies = []
    for i in range(10):
        dummyImg = validationSet.__getitem__(i)[0].unsqueeze(0)
        dummyOut = veinNet(dummyImg.to(device))[0]     
        integerLabels, confidenceTensor = collapseNetworkProbs(dummyOut)
        outputImgPair(dummyImg[0], integerLabels.unsqueeze(0).detach().cpu(), "dummy_"+ str(i) +".png")  

        imgOut = TF.to_pil_image(integerLabels.detach().cpu())
        #imgOut.save("outputImages/dummyOutInt.png")
        imgOutRGB = labelsToColorMask(imgOut)
        imgOutRGB.save("outputImages/dummyOutRGB_"+str(i) +".png")

        dummies.append(dummyImg)
    '''

    trainer = Trainer(veinNet, trainingDataLoader, validationDataLoader, device)
    startTime = time.time()
    trainer.train()
    endTime = time.time()
    print("elapsed seconds:", endTime-startTime, "elapsed minutes:", (endTime-startTime)/60)

    '''
    for ind, img in enumerate(dummies):
        dummyOutPost = veinNet(img.to(device))[0]
        integerLabels, confidenceTensor = collapseNetworkProbs(dummyOutPost)

        outputImgPair(img[0], integerLabels.unsqueeze(0).detach().cpu(), "dummyPost_" + str(ind) +".png")

        imgOut = TF.to_pil_image(integerLabels.detach().cpu())
        #imgOut.save("outputImages/dummyOutPostInt.png")
        imgOutRGB = labelsToColorMask(imgOut)
        imgOutRGB.save("outputImages/dummyOutPostRGB_" +str(ind) + ".png")
    '''


def outputImg(tensor, name="outputImg.png"):
    f = plt.figure(figsize=(4,3))
    plt.imshow(tensor.permute(1,2,0))
    plt.savefig("outputImages/"+name)

def outputImgPair(t1, t2, name="outputImgPair.png"):
    f = plt.figure(figsize=(6,2.2))
    f.add_subplot(1,2,1) #rows, cols, position of img.
    plt.imshow(t1.permute(1,2,0))
    f.add_subplot(1,2,2)
    plt.imshow(t2.permute(1,2,0))
    plt.savefig("outputImages/"+name)
  


def collapseNetworkProbs(probabilityTensor):
    #use argmax on probabilityTensor to get indicies -- using dim = 0 to collpase Channel dimension
    #print("Probability tensor:", probabilityTensor, probabilityTensor.shape)
    integerIndicies = torch.argmax(probabilityTensor, dim=0)
    #print("Int indicies: ", integerIndicies, integerIndicies.shape)
    #then use those indicies to get the confidence tensor
    confidenceTensor = torch.gather(probabilityTensor, dim=0, index=integerIndicies.unsqueeze(dim=0))
    confidenceTensor =  confidenceTensor.squeeze()
    integerIndicies = integerIndicies.to(torch.uint8)
    #print("confidence tensor: ", confidenceTensor, confidenceTensor.shape)

    return integerIndicies, confidenceTensor


def labelsToColorMask(classLabelImg):
    #go from integer class label img back to RGB mask image. Good for human understanding!
    #takes in PIL image, outputs PIL image.

    classLabelArray = np.array(classLabelImg)

    colorMask = np.zeros((classLabelArray.shape[0],classLabelArray.shape[1], 3), dtype=np.uint8)
    colorMask[np.where(classLabelArray == [0])] = [0,0,0] #actually redundant, it is already full of zeros
    colorMask[np.where(classLabelArray == [1])] = [255,0,255]
    colorMask[np.where(classLabelArray == [2])] = [255,128,0]

    return Image.fromarray(colorMask)


if __name__ == "__main__":
    main()



