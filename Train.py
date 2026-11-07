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
from Utils import *
from Trainer import *
import time
import datetime
import os

import gc

def main():
    gc.collect()
    torch.cuda.empty_cache()

    datasetFull = SegmentationDataset(rootDirectory = "TrainingSets/TrainingPatches_0.75")
    validationPercentage = 0.2
    validationSize = math.floor(len(datasetFull)*validationPercentage)
    trainSet, validationSet = torch.utils.data.random_split(datasetFull,[len(datasetFull)-validationSize, validationSize])

    print("Training Set size: ", len(trainSet))
    print("Validation Set size: ", len(validationSet))

    #The transformation/augmentation thing once you have randomly split your dataset into subsets is freakin awkward. But some good solutions here:
    #https://stackoverflow.com/questions/51782021/how-to-use-different-data-augmentation-for-subsets-in-pytorch
    trainSet.dataset = deepcopy(datasetFull) #make copy
    trainSet.dataset.isTrainingSet = True
    
    #if you only want to use portion of data:
    '''
    subSetSize = 60
    randInds = list(range(0,subSetSize ))
    randIndsV = list(range(0,int(subSetSize/4)))
    trainSubset = torch.utils.data.Subset(trainSet, randInds)
    validationSubset = torch.utils.data.Subset(validationSet, randIndsV)

    print("Training SubSet size: ", len(trainSubset))
    print("Validation SubSet size: ", len(validationSubset))
    '''

    trainSubset = trainSet
    validationSubset = validationSet

    trainingDataLoader = DataLoader(trainSubset, batch_size=18, shuffle=True)
    validationDataLoader = DataLoader(validationSubset, batch_size=18, shuffle=False) #setting shuffle to False so it sees the exact same batches during each validation

    device = findGPU()
    #device = torch.device("cpu")

    #Remember: [BxCxHxW]   ----   [Batch, Channel, Height, Width]

    print("----------------------")
    print("TRAINING")
    print("----------------------")
    veinNet = VeinSegmentationUNet().to(device)
    trainer = Trainer(veinNet, trainingDataLoader, validationDataLoader, device)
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



