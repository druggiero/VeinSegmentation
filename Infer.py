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
import os

def main():
    print("This is the inference program. Yee haw!")
    print("Loading Saved Models...")
    
    device = findGPU()
    
    veinNet = VeinSegmentationUNet().to(device)

    modelDir = "05.15.24_03.17PM"
    epochStr = "143"
    scale = 0.75

    veinNet.load_state_dict(torch.load("SavedModels/Vein/"+modelDir+"/veinNetModel_"+ epochStr  +".pt"))
    veinNet.eval() # set to eval because some layers are set to train upon creation

    compartmentModel = VeinSegmentationUNet(compartment=True).to(device)

    compartmentModelDir = "04.19.24_05.39PM"
    compartmentEpochStr = "164"

    compartmentModel.load_state_dict(torch.load("SavedModels/Compartment/"+compartmentModelDir+"/compartmentModel_"+ compartmentEpochStr  +".pt"))
    compartmentModel.eval()

    #have model run on one single patch:
    sampPath = "Infer/TestCase.png"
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
    imgOutRGB.save("Infer/TestCaseOut.png")
   
    print(compartmentLabels.size())

    compartmentLabels = TF.resize(compartmentLabels.unsqueeze(0),ogSize,interpolation=TF.InterpolationMode.NEAREST)
    compartmentOut = TF.to_pil_image(compartmentLabels.detach().cpu())
    compartmentRGB = labelsToCompartmentMask(compartmentOut)
    compartmentRGB.save("Infer/testInferOutCOMP.png")

    imageList = []
    
    #dataDirectory = "D:\\Box\\LeafImages\\Scans"
    #dataDirectory = "D:\\Box\\LeafImages\\FusionRegions\\Test_02\\PNGs"
    #dataDirectory =  "D:\\Box\\LeafImages\\b73scpl45\\PNGs"
    dataDirectory =  "D:\\Box\\LeafImages\\scpl45_insert_2026\\PNGs"
    #dataDirectory = "D:\\Box\\LeafImages\\penelope_leaves"
    #dataDirectory = "D:\\Box\\LeafImages\\lander\\pngs"
    #dataDirectory = "D:\\Box\\LeafImages\\scpl45_f7\pngs"
    #dataDirectory = "D:\\Box\\LeafImages\\brassinosteroid_scans\\2025\\pngs"

    #dataDirectory = "D:\\Box\\LeafImages\\MeasurementDebugging\\"
    #dataDirectory = "D:\\Box\\LeafImages\\VeinGWAS\\Scans"


    print("Here we go...")

    for family in os.listdir(dataDirectory):
        for file in os.listdir(dataDirectory + "\\" + family):
            if(file.endswith(".png")):
                imageList.append(dataDirectory + "\\" + family + "\\" + file)

    #outputDirectory = "D:\\Box\\LeafImages\\VeinGWAS\\OutputMasks"
    #outputDirectory += "\\"  + modelDir+"_"+epochStr
    #outputDirectory += "\\"  + "lander"
    #outputDirectory += "\\"  + "scpl45_f7"
    #outputDirectory += "\\"  + "brassinosteroid"
    #outputDirectory = "D:\\Box\\LeafImages\\brassinosteroid_scans\\2025\\OutputMasks"
    
    #outputDirectory = "D:\\Box\\LeafImages\\MeasurementDebugging\\OutputMasks"
    #outputDirectory = "D:\\Box\\LeafImages\\FusionRegions\\Test_02\\OutputMasks"
    #outputDirectory = "D:\\Box\\LeafImages\\b73scpl45\\OutputMasks"
    #outputDirectory = "D:\\Box\\LeafImages\\VeinGWAS\\OutputMasks"
    
    outputDirectory = "D:\\Box\\LeafImages\\scpl45_insert_2026\\OutputMasks"

      
    for i, inImg in enumerate(imageList):

        imgName = inImg.split("\\")[-1].split(".")[0]
        family = imgName.split("_")[0]

        print(i, inImg)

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

            #print("torch memory before compartment Mask: ", tuple(ti/1073741824 for ti in torch.cuda.mem_get_info()), torch.cuda.memory_allocated(0)/107374182.4)

            print("getting Compartment Mask...")
            leafTensor = TF.to_tensor(resizedImg).to(device).unsqueeze(0)
            originalSize = [leafTensor.shape[2],leafTensor.shape[3]]
            #print("og size", originalSize)
            compartmentModelInput = TF.resize(leafTensor,[1152,2048],interpolation=TF.InterpolationMode.BILINEAR)
            with torch.no_grad():
                compartmentModelOutput = compartmentModel(compartmentModelInput)[0]
            #print(compartmentModelOutput.size())
            compartmentLabels = collapseNetworkProbs(compartmentModelOutput)

            print("resizing compartment...")
            compartmentLabels = TF.resize(compartmentLabels.unsqueeze(0),originalSize,interpolation=TF.InterpolationMode.NEAREST)
            compartmentLabels = TF.to_pil_image(compartmentLabels.detach().cpu())
            compartmentFinal = labelsToCompartmentMask(compartmentLabels)

            os.makedirs(outputDirectory +"/"+ family, exist_ok=True)
            compartmentFinal.save(outputDirectory +"/"+ family+"/"+ imgName+"_compartments.png")

            #continue
            
            #print("torch memory before clearing: ", torch.cuda.memory_allocated(0)/107374182.4) #1073741824 bytes in gibibyte

            leafTensor = leafTensor.detach().cpu()
            compartmentModelOutput.detach().cpu()
            compartmentModelInput.detach().cpu()

            del leafTensor
            del compartmentFinal
            del compartmentLabels
            del compartmentModelInput
            del compartmentModelOutput
          
            #print("torch memory before clearing: ", torch.cuda.memory_allocated(0)/107374182.4) #1073741824 bytes in gibibyte

            #add an extra patch worth of white padding to handle inference at image edges. Will be removed before final image output
            paddingX = 512  
            paddingY = 512

            resizedImg = cv2.copyMakeBorder(resizedImg, 0, paddingY, 0, paddingX, cv2.BORDER_CONSTANT, value = (255,255,255))
            #print("Img shape with padding:", resizedImg.shape)

            inferenceSet = InferenceDataset(resizedImg)
            #inferenceLoader = DataLoader(inferenceSet, batch_size=32, shuffle=False)
            inferenceLoader = DataLoader(inferenceSet, batch_size=12, shuffle=False)

            numClasses = 7 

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
                        '''       
                        integerLabels = collapseNetworkProbs(output)
                        #note: filename is y,x
    
                        scanOut = TF.to_pil_image(patches[ind].detach().cpu())
                        scanOut.save("Infer/FullTest/PatchTest/Scan/"+str(y1).zfill(5) +"," + str(x1).zfill(5)+"_scan"+".png")

                        imgOut = TF.to_pil_image(integerLabels.detach().cpu())
                        imgOutRGB = labelsToColorMask(imgOut)
                        imgOutRGB.save("Infer/FullTest/PatchTest/"+str(y1).zfill(5) +"," + str(x1).zfill(5)+".png")
                
                        '''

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

        x2,y2 = patchSize
      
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