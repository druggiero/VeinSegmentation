import torch
from Network import VeinSegmentationUNet
from PIL import Image
import torchvision.transforms.functional as TF
import numpy as np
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
    modelDir = "07.27.22_10.35AM"
    epochStr = "062"
    #epochStr = "039"
    veinNet.load_state_dict(torch.load("SavedModels/"+modelDir+"/veinNetModel_"+ epochStr  +".pt"))
    veinNet.eval() # set to eval because some layers are set to train upon creation


    #have model run on one single patch:
    sampPath = "Infer/testInfer.png"
    sample = Image.open(sampPath).convert('L') 
    sampleTensor = TF.to_tensor(sample).to(device).unsqueeze(0)
    print(sampleTensor.shape)
    with torch.no_grad(): 
        modelOutput = veinNet(sampleTensor)[0]

    print(modelOutput.shape)
    integerLabels = collapseNetworkProbs(modelOutput)

    imgOut = TF.to_pil_image(integerLabels.detach().cpu())
    imgOutRGB = labelsToColorMask(imgOut)
    imgOutRGB.save("Infer/testInferOut.png")

    
    #going to try inferring on full image:

    
    for i, inImg in enumerate(["Infer/0051_02_b.png"]):
        leafImg = cv2.imread(inImg, cv2.IMREAD_GRAYSCALE)
        
        #Note: we were scaling things down when using the scope. But when we go to use the scanner images, re-evaluate the need for scaling
        scale = 1.0
        #scale = 1.0

        #shape returns rows x columns x channel
        newWidth = int(leafImg.shape[1] * scale)
        newHeight = int(leafImg.shape[0] * scale)

        resizeDimensions = (newWidth,newHeight)
        resizedImg = cv2.resize(leafImg, resizeDimensions, interpolation = cv2.INTER_AREA)   #INTER_NEAREST??????

        patchSize = 512
        overlap = 256  #overlap, gotta decide how to resolve the overlap

        y1=0
        x1=0

        numClasses = 3 #extract this from input somewhere

        totalConfidenceMask = torch.zeros(numClasses, newHeight, newWidth).to(device)
        patchCount = torch.zeros(newHeight, newWidth).to(device) #patchCount will keep track of how many patches have overlapped a specific pixel (should be between 1 and 4)

        with torch.no_grad(): #important to have this as well as net.eval() mode set.

            #gets the confidence scores for each class
            print("Running Inference on Full Image...")
            while(y1<resizedImg.shape[0]-patchSize):
                if(y1%1024):
                    print(str(y1) + "/" + str(resizedImg.shape[0]-patchSize))
                x1 = 0
                while(x1<resizedImg.shape[1]-patchSize):
                    x2=x1+patchSize
                    y2=y1+patchSize

                    patch = resizedImg[y1:y2,x1:x2]
                    patchTensor = TF.to_tensor(patch).to(device).unsqueeze(0)
                    modelOutput = veinNet(patchTensor)[0] #run individual patch through the model
    
                    for c in range(numClasses):
                        totalConfidenceMask[c,y1:y2,x1:x2] = modelOutput[c] + totalConfidenceMask[c,y1:y2,x1:x2]

                    patchCount[y1:y2,x1:x2] = patchCount[y1:y2,x1:x2] + 1


                    #code for outputting each patch as image:            
                    #integerLabels = collapseNetworkProbs(modelOutput)
                    #note: filename is y,x
                    #cv2.imwrite("Infer/FullTest/PatchTest"+str(y1) +"," + str(x1)+"_"+inImg.split(".")[0]+".png",patch)

                    #imgOut = TF.to_pil_image(integerLabels.detach().cpu())
                    #imgOutRGB = labelsToColorMask(imgOut)
                    #imgOutRGB.save("Infer/FullTest/PatchTest/"+str(y1).zfill(5) +"," + str(x1).zfill(5)+".png")
                    

                    x1 = x2-overlap
                y1 = y2-overlap

        #imgOutpp = TF.to_pil_image(patchCount.detach().cpu())
        #imgOutpp.save("Infer/FullTest/PatchTest/patchCount/"+str(y1).zfill(5) +"," + str(x1).zfill(5)+".png")

        #collapses scores into Integer labels
        #print(totalConfidenceMask[1, 256:512, 256:512])
        avgConfidenceMask  = totalConfidenceMask/patchCount
        #print(patchCount[256:512, 256:512])
        #print(avgConfidenceMask[1,  256:512, 256:512])
        integerLabels = collapseNetworkProbs(avgConfidenceMask)
   
        print("Outputting Mask For Image: ", inImg)
        imgOut = TF.to_pil_image(integerLabels.detach().cpu())
        imgOutRGB = labelsToColorMask(imgOut)
        imgOutRGB.save("Infer/FullTest/leafMask_"+str(i)+"_"+modelDir+"_"+epochStr+".png")

        #can also use those indicies to get confidence score for the actual highest prediction. 
        predictionScore = torch.gather(avgConfidenceMask, dim=0, index=integerLabels.to(torch.int64).unsqueeze(dim=0))
        predictionScore = predictionScore.squeeze()

        #output image highlighting confidence in prediction.
        confOut = TF.to_pil_image(predictionScore.detach().cpu())
        confOut.save("Infer/FullTest/predicScore_"+str(i)+"_"+modelDir+"_"+epochStr+".png")


if __name__ == "__main__":
    main()