#Dataset class for working within the PyTorch DataLoader framework.
import os
from torch.utils.data import Dataset 
from torchvision import io
from torchvision import transforms
import torch
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np
import matplotlib as plt
from Utils import *

import albumentations as A



class SegmentationDataset(Dataset):
    
    def __init__(self, rootDirectory):
        print("\n----------------------")
        print("DATASET INITIALIZATION")
    
        self.rootDirectory = rootDirectory  
        self.sampleDirectory = self.rootDirectory + "/Samples"
        self.maskDirectory = self.rootDirectory + "/Masks"
        self.compDirectory = self.rootDirectory + "/Compartments"
        print("----------------------")        
        print("Root Directory: ", self.rootDirectory)
        print("Sample Directory: ", self.sampleDirectory)
        print("Mask Directory: ", self.maskDirectory)
        print("Compartments Directory: ", self.compDirectory)

        self.samplePaths = []
        self.maskPaths = []
        self.compartmentPaths = []        

        #eventually we want all returned images to be of size 512 x 512 (assuming same convolution)    
        #wait why? 800x800 worked ok with cars
        self.cropWidth = 512
        self.cropHeight = 512

        for imgIndex, file in enumerate(sorted(os.listdir(self.sampleDirectory))):  #looping through files in directories
            if(file.endswith((".png", ".jpg", ".tif"))):
                try:
                    samplePath = os.path.join(self.sampleDirectory, file)  
                    maskPath = os.path.join(self.maskDirectory, os.path.splitext(file)[0].split(".")[0]+"_mask" +".png")
                    #compartmentPath = os.path.join(self.compDirectory, os.path.splitext(file)[0].split(".")[0]+"_compartments_rescaled" +".png")
                    
                    self.samplePaths.append(samplePath)
                    self.maskPaths.append(maskPath)
                    #self.compartmentPaths.append(compartmentPath)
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
        #comp = Image.open(self.compartmentPaths[index]).convert('L')
        
        #do controlled cropping here -- since we need 512x512 and start with 700
        #make it the same crop each time for the validation set for reproducability. Center of image.
        cropTop = (sample.size[1]-self.cropHeight)/2
        cropLeft = (sample.size[0]-self.cropWidth)/2

        #transforms   
        if(self.isTrainingSet):
            #do augmenting flipping transformations here, watch out for weird randomized issues....
            #print("I am the training set.")
            randomRoll = torch.randint(99, (1,1)).item()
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


            #do random cropping here. 
            cropTop = torch.randint(0, sample.size[1] - self.cropHeight, (1,1)).item()
            cropLeft = torch.randint(0, sample.size[0] - self.cropWidth, (1,1)).item()

            sample = TF.crop(sample, cropTop, cropLeft, self.cropHeight, self.cropWidth)
            mask = TF.crop(mask, cropTop, cropLeft, self.cropHeight, self.cropWidth)
            #comp = TF.crop(comp, cropTop, cropLeft, self.cropHeight, self.cropWidth)

            #experimenting with other augmentations
            '''
            dualTransform = A.Compose([A.RandomRotate90(p=0.5)])
            imageOnlyTransform = A.Compose([A.Blur(p=0.3), A.ColorJitter(brightness=0.5, p=0.5)])

            sample = np.asarray(sample)
            mask = np.asarray(mask)

            transformed = dualTransform(image=sample, mask=mask)
           
            sample = imageOnlyTransform(image = transformed['image'])['image']
            mask = transformed['mask']
            '''


            #otherwise, leave images as they are.

        

        else:
            sample = TF.crop(sample, cropTop, cropLeft, self.cropHeight, self.cropWidth)
            mask = TF.crop(mask, cropTop, cropLeft, self.cropHeight, self.cropWidth)
            #comp = TF.crop(comp, cropTop, cropLeft, self.cropHeight, self.cropWidth)

        #shoot, cannot use ToTensor transform on segmentation mask, (???) as the value is normalized between 0 and 1. So the class ID becomes awkward....
        #see information at this link: https://discuss.pytorch.org/t/multiclass-segmentation-u-net-masks-format/70979

        #sample = self.universalTransform(sample)
        #mask = self.universalTransform(mask)
        maskNP = colorMaskToLabels(mask)   
        #compNP = compartmentMaskToLabels(comp)

        sampleTensor = TF.to_tensor(sample)
       
        maskTensor = torch.from_numpy(maskNP).unsqueeze(0) #unsqueeze to give superfluous 1 dim ([CxHxW])
        #compTensor = torch.from_numpy(compNP).unsqueeze(0) 


        #sampleTensor = torch.cat((sampleTensor, compTensor), dim=0 ) #concatenate compartment patch with the sample tensor...
     

        #print(sampleTensor.shape, maskTensor.shape)
        #print("maskTensor type: !!!!!!!!!!! :  ", maskTensor.dtype)
        #testMTensor = TF.to_pil_image(maskTensor)
        #testMTensor.save("outputImages/sampleTensor.png")

        
        return sampleTensor, maskTensor


