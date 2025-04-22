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
import os

def main():
    print("This is the inference program. Yee haw!")
    print("Loading Saved Models...")
    
    device = findGPU()
    
    veinNet = VeinSegmentationUNet().to(device)

    '''previous models'''
    #modelDir = "07.21.23_09.30PM" 
    #epochStr = "074"
    #scale = 1.0

    #modelDir = "new_1.0_03.13.24_09.53PM"  
    #epochStr = "166"
    #scale = 1.0

       
    #modelDir = "new_0.75_03.15.24_12.46PM"  
    #epochStr = "200"
    #scale = 0.75

    #modelDir = "new_04.04.24_09.29PM"
    #epochStr = "128"
    #epochStr = "120"
    #epochStr = "115"
    #epochStr = "113"
    #scale = 1.0

    #modelDir = "04.25.24_03.08PM"  
    #epochStr = "142"
    #scale = 0.75


    modelDir = "05.15.24_03.17PM"
    epochStr = "143"
    scale = 0.75

    veinNet.load_state_dict(torch.load("SavedModels/Vein/"+modelDir+"/veinNetModel_"+ epochStr  +".pt"))
    veinNet.eval() # set to eval because some layers are set to train upon creation

    compartmentModel = VeinSegmentationUNet(compartment=True).to(device)

    #compartmentModelDir = "01.05.24_10.21PM"
    #compartmentEpochStr = "139"

    compartmentModelDir = "04.19.24_05.39PM"
    compartmentEpochStr = "164"
    #compartmentEpochStr = "200"
    #compartmentEpochStr = "193"
    
    #compartmentModelDir = "04.22.24_06.56PM"
    #compartmentEpochStr = "179"

    #compartmentModelDir = "04.23.24_07.50PM"
    #compartmentEpochStr = "122"

    compartmentModel.load_state_dict(torch.load("SavedModels/Compartment/"+compartmentModelDir+"/compartmentModel_"+ compartmentEpochStr  +".pt"))
    compartmentModel.eval()

    #have model run on one single patch:
    sampPath = "Infer/testInfer.png"
    sample = Image.open(sampPath).convert('L') 
    sampleTensor = TF.to_tensor(sample).to(device).unsqueeze(0)
    ogSize = [sampleTensor.shape[2],sampleTensor.shape[3]]

    with torch.no_grad(): 
        modelOutput = veinNet(sampleTensor)[0]
        compartmentOutput = compartmentModel(TF.resize(sampleTensor,[1152,2048],interpolation=TF.InterpolationMode.BILINEAR))[0]

    integerLabels = collapseNetworkProbs(modelOutput)
    compartmentLabels = collapseNetworkProbs(compartmentOutput)
 
    imgOut = TF.to_pil_image(integerLabels.detach().cpu())
    imgOutRGB = labelsToColorMask(imgOut)
    imgOutRGB.save("Infer/testInferOut.png")

    print(compartmentLabels.size())

    compartmentLabels = TF.resize(compartmentLabels.unsqueeze(0),ogSize,interpolation=TF.InterpolationMode.NEAREST)
    compartmentOut = TF.to_pil_image(compartmentLabels.detach().cpu())
    compartmentRGB = labelsToCompartmentMask(compartmentOut)
    compartmentRGB.save("Infer/testInferOutCOMP.png")

    imageList = []
    
    #dataDirectory = "D:\\Box\\LeafImages\\Scans"
    #dataDirectory = "D:\\Box\\LeafImages\\penelope_leaves"
    dataDirectory = "D:\\Box\\LeafImages\\brassinosteroid_scans\\PNGs"
    for family in os.listdir(dataDirectory):
        for file in os.listdir(dataDirectory + "\\" + family):
            if(file.endswith(".png")):
                imageList.append(dataDirectory + "\\" + family + "\\" + file)

    outputDirectory = "D:\\Box\\LeafImages\\OutputMasks"
    outputDirectory += "\\"  + modelDir+"_"+epochStr

 
    #targetting inference:
    imagesToTest = ["0055_01_b.png", "0055_02_b.png", "0068_02_a.png", "0080_02_a.png", 
                    "0121_03_b.png", "0121_01_a.png", "0121_01_b.png",
                    "0125_02_b.png", "0132_02_b.png", "0132_02_a.png", 
                    "0132_03_b.png", "0143_02_b.png", "0171_02_a.png", "0171_02_b.png",
                    "0172_01_a.png", "0182_01_b.png", "0182_02_a.png", "0183_01_a.png", "0249_02_b.png", "0259_02_a.png", "0259_02_b.png", 
                    "0268_01_a.png", "0270_01_b.png", "0287_02_a.png",
                    "0312_02_a.png", "0329_02_a.png", "0329_01_b.png", "0329_01_a.png",
                    "0335_02_b.png", "0351_01_b.png", "0351_02_b.png", "0354_03_a.png", "0363_02_b.png", "0364_01_a.png",
                    "0381_01_b.png", "0381_02_b.png", "0423_01_b.png", "0451_02_a.png", "0451_03_a.png", 
                    "0451_03_b.png", "0502_03_b.png", "0508_01_a.png", "0508_01_b.png", 
                    "0508_02_a.png", "0508_03_a.png", "0515_03_a.png", "0526_01_a.png",
                    "0551_03_b.png", "0573_03_a.png", "0613_01_a.png", "0613_01_b.png", "0613_02_b.png",
                    "0613_03_a.png", "0895_02_b.png", "0915_01_a.png", 
                    "0921_01_c.png", "0927_03_b.png", "1467_03_a.png", "1467_03_b.png", 
                    "1470_02_a.png", "1470_03_a.png", "1470_03_b.png", "1470_02_b.png",
                    "1474_01_a.png", "1474_01_b.png", "1474_02_a.png", "1474_02_b.png", "1474_03_a.png","1474_03_b.png",
                    "1568_01_a.png", "1568_03_a.png", "1568_03_b.png", "1577_02_a.png",
                    "2536_01_a.png", "2536_26_a.png", "2546_02_a.png"]
    
    '''
    imageList = []
   
    for i in imagesToTest:
        family = i.split("_")[0]
        print(family)
        imageList.append(dataDirectory + "\\" + family + "\\" + i)
        '''
      
     
    #inferring on full images:    
    #for i, inImg in enumerate(inferFullTestList):
    #for i, inImg in enumerate(["Infer/testInferR.png"]):
    for i, inImg in enumerate(imageList):

        imgName = inImg.split("\\")[-1].split(".")[0]
        family = imgName.split("_")[0]

        #first check if output mask for this model already exists.
        if not os.path.exists(outputDirectory +"/"+ family+"/"+ imgName+".png"):
        #if not os.path.exists(outputDirectory +"/"+ family+"/"+ imgName+"_compartments.png"):
            print("\nInfer: ", imgName)
            leafImg = cv2.imread(inImg, cv2.IMREAD_GRAYSCALE)

            #shape returns rows x columns x channel
            newWidth = int(leafImg.shape[1] * scale)
            newHeight = int(leafImg.shape[0] * scale)

            resizeDimensions = (newWidth,newHeight)
            resizedImg = cv2.resize(leafImg, resizeDimensions, interpolation = cv2.INTER_AREA)   

            print("torch memory before compartment Mask: ", tuple(ti/1073741824 for ti in torch.cuda.mem_get_info()), torch.cuda.memory_allocated(0)/107374182.4)

            print("getting Compartment Mask...")
            leafTensor = TF.to_tensor(resizedImg).to(device).unsqueeze(0)
            originalSize = [leafTensor.shape[2],leafTensor.shape[3]]
            print("og size", originalSize)
            compartmentModelInput = TF.resize(leafTensor,[1152,2048],interpolation=TF.InterpolationMode.BILINEAR)
            with torch.no_grad():
                compartmentModelOutput = compartmentModel(compartmentModelInput)[0]
            print(compartmentModelOutput.size())
            compartmentLabels = collapseNetworkProbs(compartmentModelOutput)

            print("resizing compartment...")
            compartmentLabels = TF.resize(compartmentLabels.unsqueeze(0),originalSize,interpolation=TF.InterpolationMode.NEAREST)
            compartmentLabels = TF.to_pil_image(compartmentLabels.detach().cpu())
            compartmentFinal = labelsToCompartmentMask(compartmentLabels)

            os.makedirs(outputDirectory +"/"+ family, exist_ok=True)
            compartmentFinal.save(outputDirectory +"/"+ family+"/"+ imgName+"_compartments.png")

            #continue
            
            
            print("torch memory before clearing: ", torch.cuda.memory_allocated(0)/107374182.4) #1073741824 bytes in gibibyte

            leafTensor = leafTensor.detach().cpu()
            compartmentModelOutput.detach().cpu()
            compartmentModelInput.detach().cpu()

            del leafTensor
            del compartmentFinal
            del compartmentLabels
            del compartmentModelInput
            del compartmentModelOutput
          
            #continue

            print("torch memory before clearing: ", torch.cuda.memory_allocated(0)/107374182.4) #1073741824 bytes in gibibyte

            #make sure to add same padding technique to Patch Extraction as well to be consistent. 
            #test with a weirdly sized patch, make sure it infers on entire thing.

            #add an extra patch worth of white padding to handle inference at image edges. Will be removed before final image output
            paddingX = 512  
            paddingY = 512

            resizedImg = cv2.copyMakeBorder(resizedImg, 0, paddingY, 0, paddingX, cv2.BORDER_CONSTANT, value = (255,255,255))
            #print("Img shape with padding:", resizedImg.shape)

            inferenceSet = InferenceDataset(resizedImg)
            #inferenceLoader = DataLoader(inferenceSet, batch_size=32, shuffle=False)
            inferenceLoader = DataLoader(inferenceSet, batch_size=12, shuffle=False)

            numClasses = 7 #extract this from input somewhere

            totalConfidenceMask = torch.zeros(numClasses, resizedImg.shape[0], resizedImg.shape[1]).to(device)
            patchCount = torch.zeros(resizedImg.shape[0], resizedImg.shape[1]).to(device) #patchCount will keep track of how many patches have overlapped a specific pixel (should be between 1 and 4)
        
            del resizedImg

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


            del totalConfidenceMask, patchCount

            print("Cropping temporary padding...")
            avgConfidenceMask = TF.crop(avgConfidenceMask,0,0,(avgConfidenceMask.shape[1]-paddingY), avgConfidenceMask.shape[2]-paddingX) #removing temporary padding before outputting inference image
            #print(patchCount[256:512, 256:512])
            #print(avgConfidenceMask[1,  256:512, 256:512])
            print("Collapsing logits:")
            integerLabels = collapseNetworkProbs(avgConfidenceMask)
    
            print("Outputting Mask For Image: ", inImg)

            imgOut = TF.to_pil_image(integerLabels.detach().cpu())
            imgOutRGB = labelsToColorMask(imgOut)
            imgOutRGB.save(outputDirectory +"/"+ family+"/"+ imgName+".png")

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

            del avgConfidenceMask, integerLabels, predictionScore, predictionScore2
            del imgOut, imgOutRGB

            torch.cuda.empty_cache()

            #output image highlighting confidence in prediction.
            #confOut = TF.to_pil_image(predictionScore2)
            #confOut.save(outputDirectory +"/"+ family+"/"+ imgName+"_"+"predicScore"+".png")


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