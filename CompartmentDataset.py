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
from Utils import compartmentMaskToLabels

import albumentations as A

class CompartmentDataset(Dataset):
    
    def __init__(self, rootDirectory):
        print("\n----------------------")
        print("COMPARTMENT DATASET INITIALIZATION")
    
        self.rootDirectory = rootDirectory  
        self.sampleDirectory = self.rootDirectory + "/Samples"
        self.maskDirectory = self.rootDirectory + "/Masks"
        print("----------------------")        
        print("Root Directory: ", self.rootDirectory)
        print("Sample Directory: ", self.sampleDirectory)
        print("Mask Directory: ", self.maskDirectory)

        self.samplePaths = []
        self.maskPaths = []        

        os.makedirs(self.sampleDirectory+"/Small", exist_ok=True)
        os.makedirs(self.maskDirectory+"/Small", exist_ok=True)

        #go through compartment full size files, resize if smaller version does not exist

        for imgIndex, file in enumerate(sorted(os.listdir(self.sampleDirectory))):  #looping through files in directories
            if(file.endswith((".png", ".jpg", ".tif"))):

                fullSamplePath = os.path.join(self.sampleDirectory, os.path.splitext(file)[0].split(".")[0] +".png")
                fullMaskPath =   os.path.join(self.maskDirectory, os.path.splitext(file)[0].split(".")[0]+"_mask"+".png")

                smallSamplePath = os.path.join(self.sampleDirectory+"/Small", os.path.splitext(file)[0].split(".")[0]+"_small" +".png")  
                smallMaskPath = os.path.join(self.maskDirectory+"/Small", os.path.splitext(file)[0].split(".")[0]+"_small"+"_mask" +".png")

                if(not os.path.exists(smallSamplePath)):
                    print("Resizing: ", fullSamplePath)
                    s = Image.open(fullSamplePath).convert('L')
                    s = TF.resize(s,[1152,2048],interpolation=TF.InterpolationMode.BILINEAR)
                    s.save(smallSamplePath)

                if(not os.path.exists(smallMaskPath)):
                    print("Resizing: ", fullMaskPath)
                    m = Image.open(fullMaskPath).convert('L')
                    m = TF.resize(m,[1152,2048],interpolation=TF.InterpolationMode.NEAREST)
                    m.save(smallMaskPath)
                
                try:
                    samplePath = os.path.join(self.sampleDirectory+"/Small", os.path.splitext(file)[0].split(".")[0]+"_small" +".png")  
                    maskPath = os.path.join(self.maskDirectory+"/Small", os.path.splitext(file)[0].split(".")[0]+"_small" +"_mask"+".png")
                    self.samplePaths.append(samplePath)
                    self.maskPaths.append(maskPath)
                except Exception as e:
                    print(str(e))
                    pass

        self.isTrainingSet = False

    def __len__(self):
        return len(self.samplePaths)

    def __getitem__(self, index):
        #print("Getting item: ", self.samplePaths[index],self.maskPaths[index])
        sample = Image.open(self.samplePaths[index]).convert('L') #bringing sample in as grayscale
        mask = Image.open(self.maskPaths[index]).convert('L')
        
        #transforms   
        if(self.isTrainingSet):
            #do augmenting flipping transformations here, watch out for weird randomized issues....
            #print("I am the training set.")
            randomRoll = torch.randint(99, (1,1)).item()
            #print("RandomRoll:", randomRoll)
            if randomRoll<50:
                #print("hflip")
                sample = TF.hflip(sample)
                mask = TF.hflip(mask)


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


        #sample = TF.resize(sample,[720,1280],interpolation=TF.InterpolationMode.BILINEAR) 
        #mask = TF.resize(mask,[720, 1280], interpolation=TF.InterpolationMode.NEAREST)

        maskNP = compartmentMaskToLabels(mask)   
        sampleTensor = TF.to_tensor(sample)
    
        #mask = TF.to_tensor(mask)
        maskTensor = torch.from_numpy(maskNP).unsqueeze(0) #unsqueeze to give superfluous 1 dim ([CxHxW])

        testMTensor = TF.to_pil_image(maskTensor)

        #mask.save("compartmentMaskTest.png")
        #sample.save("compartmentSampleTest.png")
        
        return sampleTensor, maskTensor


