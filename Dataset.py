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

        #eventually we want all returned images to be of size 512 x 512 (assuming same convolution)    
        #wait why? 800x800 worked ok with cars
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
            #do augmenting flipping transformations here, watch out for weird randomized issues....
            #print("I am the training set.")
            randomRoll = torch.randint(99, (1,1)).item()
            #print("RandomRoll:", randomRoll)
            if randomRoll<25:
                #print("hflip")
                sample = TF.hflip(sample)
                mask = TF.hflip(mask)
            elif randomRoll>=25 and randomRoll<50:
                #print("vflip")
                sample = TF.vflip(sample)
                mask = TF.vflip(mask)
            elif randomRoll>=50 and randomRoll<75:
                #print("180flip")
                sample = TF.hflip(TF.vflip(sample))
                mask = TF.hflip(TF.vflip(mask))


            #do random cropping here. 
            cropTop = torch.randint(0, sample.size[1] - self.cropHeight, (1,1)).item()
            cropLeft = torch.randint(0, sample.size[0] - self.cropWidth, (1,1)).item()

            #otherwise, leave images as they are.

        
        #optional resize...wonder if this screws up the mask integrity at all? 
        #sample = TF.resize(sample, [801,1200])
        #mask = TF.resize(mask, [801,1200])

        sample = TF.crop(sample, cropTop, cropLeft, self.cropHeight, self.cropWidth)
        mask = TF.crop(mask, cropTop, cropLeft, self.cropHeight, self.cropWidth)

        #shoot, cannot use ToTensor transform on segmentation mask, (???) as the value is normalized between 0 and 1. So the class ID becomes awkward....
        #see information at this link: https://discuss.pytorch.org/t/multiclass-segmentation-u-net-masks-format/70979

        #sample = self.universalTransform(sample)
        #mask = self.universalTransform(mask)
        maskNP = self.maskTransform(mask, allClass=True)

        sampleTensor = TF.to_tensor(sample)
        #mask = TF.to_tensor(mask)
        maskTensor = torch.from_numpy(maskNP).unsqueeze(0) #unsqueeze to give superfluous 1 dim ([CxHxW])

        #print("maskTensor type: !!!!!!!!!!! :  ", maskTensor.dtype)
        #testMTensor = TF.to_pil_image(maskTensor)
        #testMTensor.save("outputImages/sampleTensor.png")

        
        return sampleTensor, maskTensor

    
    def maskTransform(self, rawMask, oneHot = False, allClass = False):
        #custom transform to convert from RGB mask to single channel integer class labels.     
        #I'd like an extra flag to do classlabel -> one-hot encoding too. Just in case this is needed at some point (maybe with different loss functions?)
   
        rawMaskNP = np.asarray(rawMask)
        #note: for bianry case, converting a grayscale PIL to a numpy array just puts it as 0 - 1 right off the bat, automatic class labels.

        #numpy is rgb, not bgr like opencv
        classLabelMask = np.zeros((self.cropHeight,self.cropWidth), dtype=np.uint8)
        classLabelMask[np.where((rawMaskNP == [0,0,0]).all(axis=2))] = [0] #not Vein (actually redundant, it is already full of zeros), black
        classLabelMask[np.where((rawMaskNP == [255,128,0]).all(axis=2))] = [1] #not leaf, orange
        classLabelMask[np.where((rawMaskNP == [255,0,255]).all(axis=2))] = [2] #lateral, magenta

        if allClass == True:
            classLabelMask[np.where((rawMaskNP == [0,255,255]).all(axis=2))] = [3] #primary intermediates, cyan
            classLabelMask[np.where((rawMaskNP == [255,255,255]).all(axis=2))] = [3] #'secondary' intermediates, white
            classLabelMask[np.where((rawMaskNP == [0,255,0]).all(axis=2))] = [5] #small intermediates, green
            classLabelMask[np.where((rawMaskNP == [0,0,255]).all(axis=2))] = [6] #transverse, blue
            classLabelMask[np.where((rawMaskNP == [255,255,0]).all(axis=2))] = [7] #fusion/anastomosis, yellow
        

        #classLabelMaskPIL = Image.fromarray(classLabelMask)
        #classLabelMaskPIL.save("outputImages/what.png")

        return classLabelMask


