import torch
from CompartmentDataset import CompartmentDataset 
from torch.utils.data import DataLoader
from Network import VeinSegmentationUNet
import matplotlib.pyplot as plt
from torchvision import transforms
import math
from copy import deepcopy
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
from Utils import *
from Trainer import *
import time
import datetime
import os

Image.MAX_IMAGE_PIXELS = None #prevents DecompressionBombError w/ max image size

def main():
    datasetFull = CompartmentDataset(rootDirectory = "D:\\Box\\LeafImages\\TrainingSets\\Compartments")

    validationPercentage = 0.2
    validationSize = math.floor(len(datasetFull)*validationPercentage)
    trainSet, validationSet = torch.utils.data.random_split(datasetFull,[len(datasetFull)-validationSize, validationSize])

    print("Training Set size: ", len(trainSet))
    print("Validation Set size: ", len(validationSet))

    #The transformation/augmentation thing once you have randomly split your dataset into subsets is freakin awkward. But some good solutions here:
    #https://stackoverflow.com/questions/51782021/how-to-use-different-data-augmentation-for-subsets-in-pytorch
    trainSet.dataset = deepcopy(datasetFull) #make copy
    trainSet.dataset.isTrainingSet = True

    '''
    #if you only want to use portion of data:
    subSetSize = 600
    randInds = list(range(0,subSetSize ))
    randIndsV = list(range(0,int(subSetSize/4)))
    trainSubset = torch.utils.data.Subset(trainSet, randInds)
    validationSubset = torch.utils.data.Subset(validationSet, randIndsV)
    '''
    trainSubset = trainSet
    validationSubset = validationSet
    
    #print("Training SubSet size: ", len(trainSubset))
    #print("Validation SubSet size: ", len(validationSubset))
    
    
    trainingDataLoader = DataLoader(trainSubset, batch_size=2, shuffle=True)
    validationDataLoader = DataLoader(validationSubset, batch_size=2, shuffle=False) #setting shuffle to False so it sees the exact same batches during each validation

    #Some code to output examples from training and validation set.

    trainS, trainM = trainSet.__getitem__(0)

    device = findGPU()
    #device = torch.device("cpu")

    #[BxCxHxW]   ----   [Batch, Channel, Height, Width]

    print("----------------------")
    print("TRAINING COMPARTMENT MODEL")
    print("----------------------")
    veinNet = VeinSegmentationUNet(compartment=True).to(device)
    trainer = Trainer(veinNet, trainingDataLoader, validationDataLoader, device, compartment=True)
    startTime = time.time()
    trainer.train()
    endTime = time.time()
    print("----------------------")
    print("ALL TRAINING COMPLETE")
    print("----------------------")
    print("\nTraining Time:", round((endTime-startTime)/60, 4), "minutes")


    print("\nAll done!")

if __name__ == "__main__":
    main()



