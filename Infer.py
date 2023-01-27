from audioop import avg
import torch
from Network import VeinSegmentationUNet
from PIL import Image
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader
from torch.utils.data import Dataset 
import numpy as np
from tqdm import tqdm
import cv2
from Utils import *
import random

def main():
    print("This is the inference program. Yee haw!")
    print("Loading Saved Model...")

    '''
    So with inference it is important to keep in mind that the way
    this is set up, I guess we should run the model on the same type of the device it was trained on (CPU or GPU)??? 
    Does that really matter?
    Maybe can make the inference more flexible later?? Look into this. Test! '''
    
    print("FINDING GPU")
    print("----------------------")
    print("Currently running CUDA Version: ", torch.version.cuda)
    #pointing to our GPU if available
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("Running on GPU. Device: ", device)
    else:
        device = torch.device("cpu")
        print("Running on CPU. Device: ", device)

    veinNet = VeinSegmentationUNet().to(device)
    modelDir = "01.03.23_01.53PM_0.5"
    epochStr = "050"
    veinNet.load_state_dict(torch.load("SavedModels/"+modelDir+"/veinNetModel_"+ epochStr  +".pt"))
    veinNet.eval() # set to eval because some layers are set to train upon creation


    #have model run on one single patch:
    sampPath = "Infer/testInfer.png"
    sample = Image.open(sampPath).convert('L') 
    sampleTensor = TF.to_tensor(sample).to(device).unsqueeze(0)
    with torch.no_grad(): 
        modelOutput = veinNet(sampleTensor)[0]

    integerLabels = collapseNetworkProbs(modelOutput)

    imgOut = TF.to_pil_image(integerLabels.detach().cpu())
    imgOutRGB = labelsToColorMask(imgOut)
    imgOutRGB.save("Infer/testInferOut.png")

    
    #going to try inferring on full image:

    
    for i, inImg in enumerate(["Infer/0050_01_b.png", "Infer/0051_01_b.png", "Infer/0051_02_a.png", "Infer/0061_02_a.png", "Infer/0074_02_a.png", "Infer/0152_01_a.png"]):
    #for i, inImg in enumerate(["Infer/testInferR.png"]):
        leafImg = cv2.imread(inImg, cv2.IMREAD_GRAYSCALE)
        
        #scale = 0.75
        scale = 0.5

        #shape returns rows x columns x channel
        newWidth = int(leafImg.shape[1] * scale)
        newHeight = int(leafImg.shape[0] * scale)

        resizeDimensions = (newWidth,newHeight)
        resizedImg = cv2.resize(leafImg, resizeDimensions, interpolation = cv2.INTER_AREA)   #INTER_NEAREST?????? obviously for mask should be INTER_NEAREST. But what about for sample?

        #make sure to add same padding technique to Patch Extraction as well to be consistent. 
        #test with a weirdly sized patch, make sure it infers on entire thing.

        #add an extra patch worth of white padding to handle inference at image edges. Will be removed before final image output
        paddingX = 512  
        paddingY = 512

        resizedImg = cv2.copyMakeBorder(resizedImg, 0, paddingY, 0, paddingX, cv2.BORDER_CONSTANT, value = (255,255,255))
        #print("Img shape with padding:", resizedImg.shape)

        inferenceSet = InferenceDataset(resizedImg)
        inferenceLoader = DataLoader(inferenceSet, batch_size=12, shuffle=False)

        numClasses = 8 #extract this from input somewhere

        totalConfidenceMask = torch.zeros(numClasses, resizedImg.shape[0], resizedImg.shape[1]).to(device)
        patchCount = torch.zeros(resizedImg.shape[0], resizedImg.shape[1]).to(device) #patchCount will keep track of how many patches have overlapped a specific pixel (should be between 1 and 4)


        with torch.no_grad(): #important to have this as well as net.eval() mode set.

            #gets the confidence scores for each class
            print("Running Inference on Full Image...")
            for patchBatch in tqdm(inferenceLoader):
            
                patches, coordinates = patchBatch
                modelOutputs = veinNet(patches.to(device)) #run patch batch through model
           
                for ind, output in enumerate(modelOutputs):
                    y1,y2,x1,x2 = [int(c) for c in coordinates[ind].tolist()]
                    for c in range(numClasses):
                        totalConfidenceMask[c,y1:y2,x1:x2] = output[c] + totalConfidenceMask[c,y1:y2,x1:x2]
                    patchCount[y1:y2,x1:x2] = patchCount[y1:y2,x1:x2] + 1


        #code for outputting each patch as image:            
        #integerLabels = collapseNetworkProbs(modelOutput)
        #note: filename is y,x
        #cv2.imwrite("Infer/FullTest/PatchTest"+str(y1) +"," + str(x1)+"_"+inImg.split(".")[0]+".png",patch)

        #imgOut = TF.to_pil_image(integerLabels.detach().cpu())
        #imgOutRGB = labelsToColorMask(imgOut)
        #imgOutRGB.save("Infer/FullTest/PatchTest/"+str(y1).zfill(5) +"," + str(x1).zfill(5)+".png")
        
        #imgOutpp = TF.to_pil_image(patchCount.detach().cpu())
        #imgOutpp.save("Infer/FullTest/PatchTest/patchCount/"+str(y1).zfill(5) +"," + str(x1).zfill(5)+".png")


        #collapses scores into Integer labels
        #print(totalConfidenceMask[1, 256:512, 256:512])

        totalConfidenceMask = totalConfidenceMask.detach().cpu()
        patchCount = patchCount.detach().cpu()
        avgConfidenceMask  = totalConfidenceMask/patchCount
        avgConfidenceMask = avgConfidenceMask.detach().cpu()

        print("Cropping temporary padding...")
        avgConfidenceMask = TF.crop(avgConfidenceMask,0,0,(avgConfidenceMask.shape[1]-paddingY), avgConfidenceMask.shape[2]-paddingX) #removing temporary padding before outputting inference image
        #print(patchCount[256:512, 256:512])
        #print(avgConfidenceMask[1,  256:512, 256:512])
        print("Collapsing probabilities:")
        integerLabels = collapseNetworkProbs(avgConfidenceMask)
   
        print("Outputting Mask For Image: ", inImg)
        imgOut = TF.to_pil_image(integerLabels.detach().cpu())
        imgOutRGB = labelsToColorMask(imgOut)
        imgOutRGB.save("Infer/FullTest/leafMask_"+str(i)+"_"+modelDir+"_"+epochStr+".png")

        #can also use those indicies to get confidence score for the actual highest prediction. 
        predictionScore = torch.gather(avgConfidenceMask, dim=0, index=integerLabels.to(torch.int64).unsqueeze(dim=0))
        predictionScore = predictionScore.squeeze()

       # print("before norm:")
        #predictionScore = torch.nan_to_num(predictionScore, nan=0)  #only until we can fix patching so it hits edges and there are no NaN vals. It works, but is 0 really the lowest?
        miny, maxy =  predictionScore.min(), predictionScore.max() 
        #print("miny, maxy", miny, maxy)
        
        #val, ind = torch.kthvalue(torch.unique(predictionScore.flatten()), 2) #again, just a stopgap until we get a patch edge fix. this way it shouldn't pick 0 as the minimum...? 
        #do we even know that all the predictionscores are even positive?
        #print("val")
        #miny = val  
        #print(val)

        #print("miny maxy", miny, maxy)
        predictionScore2 = (predictionScore - miny)/(maxy-miny)
        #print("after norm:")
        #print(predictionScore2)
           

        #output image highlighting confidence in prediction.
        #confOut = TF.to_pil_image(predictionScore.detach().cpu())
        confOut = TF.to_pil_image(predictionScore2)
        confOut.save("Infer/FullTest/predicScore_"+str(i)+"_"+modelDir+"_"+epochStr+".png")



class InferenceDataset(Dataset):
    '''makes inference dataset out of single leaf image'''
    def __init__(self, image):

        self.coordinateList = []
        self.image = image

        print("Building Inference Dataset...")
        y1=0
        x1=0
      
        patchSize = 512
        overlap = 275

        while(y1<self.image.shape[0]-patchSize):
            x1 = 0
            while(x1<self.image.shape[1]-patchSize):
                x2=x1+patchSize
                y2=y1+patchSize

                self.coordinateList.append([y1,y2,x1,x2])
                #print(self.coordinateList)

                x1 = x2-overlap

            y1 = y2-overlap


    def __len__(self):
        return len(self.coordinateList)

    def __getitem__(self, index):

        y1 = self.coordinateList[index][0]
        y2 = self.coordinateList[index][1]
        x1 = self.coordinateList[index][2]
        x2 = self.coordinateList[index][3]

        #print("grabbing patch at:", y1,y2,x1,x2)

        patch = self.image[y1:y2,x1:x2]
        patchTensor = TF.to_tensor(patch)
        return patchTensor, torch.Tensor(self.coordinateList[index])


if __name__ == "__main__":
    main()