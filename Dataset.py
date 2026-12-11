#Dataset class for working within the PyTorch DataLoader framework.
import os
from torch.utils.data import Dataset 
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from Utils import *

class SegmentationDataset(Dataset):
    
    def __init__(self, rootDirectory):
        print("\n----------------------")
        print("DATASET INITIALIZATION")
    
        self.rootDirectory = rootDirectory  
        self.sampleDirectory = self.rootDirectory + "/Samples"
        self.maskDirectory = self.rootDirectory + "/Masks"

        print("----------------------")        
        print("Root Directory: ", self.rootDirectory)
        print("Sample Directory: ", self.sampleDirectory)
        print("Mask Directory: ", self.maskDirectory)

        self.samplePaths = []
        self.maskPaths = []    

        self.cropWidth = 512
        self.cropHeight = 512

        for imgIndex, file in enumerate(sorted(os.listdir(self.sampleDirectory))):  #looping through files in directories
            if(file.endswith((".png", ".jpg", ".tif"))):
                try:
                    samplePath = os.path.join(self.sampleDirectory, file)  
                    maskPath = os.path.join(self.maskDirectory, os.path.splitext(file)[0].split(".")[0]+"_mask" +".png")

                    self.samplePaths.append(samplePath)
                    self.maskPaths.append(maskPath)
                except Exception as e:
                    print(str(e))
                    pass

        #self.sampleTransform = transforms.Grayscale()
        #self.universalTransform = transforms.Compose([transforms.Resize((600,900)), transforms.ToTensor()]) #note:make sure resizing and toTensor doesn't screw up class labels...

        self.isTrainingSet = False

    def __len__(self):
        return len(self.samplePaths)

    def __getitem__(self, index):
        #print("Getting item: ", self.samplePaths[index],self.maskPaths[index])
        sample = Image.open(self.samplePaths[index]).convert('L') #bringing sample in as grayscale
        mask = Image.open(self.maskPaths[index]).convert('RGB')
        
        #do controlled cropping here -- since we need 512x512 and start with 700
        #make it the same crop each time for the validation set for reproducability. Center of image.
        cropTop = (sample.size[1]-self.cropHeight)/2
        cropLeft = (sample.size[0]-self.cropWidth)/2

        #transforms   
        if(self.isTrainingSet):
            #do augmenting flipping transformations here
            
            #print("I am the training set.")
            randomRoll = torch.randint(100, (1,1)).item()
            #print("RandomRoll:", randomRoll)
            if randomRoll<25:
                #print("hflip")
                sample = TF.hflip(sample)
                mask = TF.hflip(mask)
                #comp = TF.hflip(comp)
            elif randomRoll>=25 and randomRoll<50:
                #print("vflip")
                sample = TF.vflip(sample)
                mask = TF.vflip(mask)
                #comp = TF.hflip(comp)
            elif randomRoll>=50 and randomRoll<75:
                #print("180flip")
                sample = TF.hflip(TF.vflip(sample))
                mask = TF.hflip(TF.vflip(mask))
                #comp = TF.hflip(comp)

            #otherwise, leave images as they are.

            #do random cropping here. 
            cropTop = torch.randint(0, sample.size[1] - self.cropHeight, (1,1)).item()
            cropLeft = torch.randint(0, sample.size[0] - self.cropWidth, (1,1)).item()

            sample = TF.crop(sample, cropTop, cropLeft, self.cropHeight, self.cropWidth)
            mask = TF.crop(mask, cropTop, cropLeft, self.cropHeight, self.cropWidth)
         
        else:
            sample = TF.crop(sample, cropTop, cropLeft, self.cropHeight, self.cropWidth)
            mask = TF.crop(mask, cropTop, cropLeft, self.cropHeight, self.cropWidth)
   
        maskNP = colorMaskToLabels(mask)   
        sampleTensor = TF.to_tensor(sample)
        maskTensor = torch.from_numpy(maskNP).unsqueeze(0) #unsqueeze to give superfluous 1 dim ([CxHxW])

        return sampleTensor, maskTensor


