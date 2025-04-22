import torch
from Network import VeinSegmentationUNet
from PIL import Image
import cv2
from Utils import *
import numpy as np
import os
import torchvision.transforms

import matplotlib as mpl



def activationMapping(model, device):
    os.makedirs("FeatureVisualization/ActivationMaps/", exist_ok=True)

    #### do activation mapping here...
    sampPath = "FeatureVisualization/blade_0.75.png"
    sample = Image.open(sampPath).convert('L') 
    sampleTensor = TF.to_tensor(sample).to(device).unsqueeze(0)
    print(sampleTensor.shape)

    #tutorial on fwd hooks: https://web.stanford.edu/~nanbhas/blog/forward-hooks-pytorch/
    activations = {}
    def getActivation(name):
        #the hook signature
        def hook(model, input, output):
            activations[name] = output.detach()  #.detach() if you don't need the gradient
        return hook

    layerList = [model.downConv1, model.downConv2, model.downConv3,
                  model.downConv4, model.downConv5, model.upConv1, 
                  model.upConv2, model.upConv3, model.upConv4, model.out]


    for j,layer in enumerate(layerList):
   
        hook = layer.register_forward_hook(getActivation('comp'))

        model.requires_grad = False
        scores  = model.forward(sampleTensor)
        integerLabels = collapseNetworkProbs(scores[0])
        imgOutRGB = labelsToColorMask(TF.to_pil_image(integerLabels.detach().cpu()))
        imgOutRGB.save("FeatureVisualization/ActivationMaps/output.png")

        mpl.use("agg")
        colorMap = mpl.cm.get_cmap('viridis')

        dcopy = activations['comp']
        print(dcopy.shape[1])

        #normalize between 0-1 (for image visualization purposes only!!) 
        miny, maxy =  dcopy[0].min(), dcopy[0].max() 
        dcopy[0] = (dcopy[0] - miny)/(maxy-miny)
        
        os.makedirs("FeatureVisualization/ActivationMaps/"+str(j), exist_ok=True)

        for i in range(dcopy.shape[1]):
            outy =  TF.to_pil_image(dcopy[0][i].cpu())
            outy = np.array(outy)
            outy = colorMap(outy)
            outy = np.uint8(outy * 255)
            outy = Image.fromarray(outy)
            outy.save("FeatureVisualization/ActivationMaps/"+str(j)+"/featureMap_" +str(i).zfill(3) + ".png")
            
        hook.remove()



def main():
    print("Some feature visualization code.")
    device = findGPU()

    model = VeinSegmentationUNet().to(device)
    #modelDir = "07.21.23_09.30PM"
    #epochStr = "074"

    modelDir = "05.15.24_03.17PM"
    epochStr = "143"

    model.load_state_dict(torch.load("SavedModels/Vein/"+modelDir+"/veinNetModel_"+ epochStr  +".pt"))
    model.eval() # set to eval because some layers are set to train upon creation

    activationMapping(model,device)

    sdfsdfsdf

    ## Deep-dream style Feature Viz:
    os.makedirs("FeatureVisualization/DeepDream/", exist_ok=True)

    sampPath = "FeatureVisualization/beaver.png"
    sample = Image.open(sampPath).convert('L') 
    sampleTensor = TF.to_tensor(sample).to(device).unsqueeze(0)

    noiseTensor = torch.rand(1,1,512,512).to(device)
    #print("Image currently requires grad:", noiseTensor.requires_grad)

    #noiseTensor = sampleTensor
    saveTensor("FeatureVisualization/noise.png", noiseTensor)

    noiseTensor = sampleTensor

    #record operations on the image tensor!
    noiseTensor.requires_grad_()
    #print("Image currently requires grad:", noiseTensor.requires_grad)

    #learningRate = 0.5
    learningRate = 0.4

    print("grad:", noiseTensor.grad)
    #noiseTensor.grad = torch.zeros(1,1,512,512)

    model.requires_grad = False # needed?
    jitter = torchvision.transforms.ColorJitter(brightness=0.05, contrast=0.1)


    for i in range(1800):
        scores  = model.forward(noiseTensor)
        integerLabels = collapseNetworkProbs(scores[0])

        # 0 - not vein, black
        # 1 - not leaf, orange
        # 2 - lateral, magenta
        # 3 - primary intermediates, cyan
        # 4 - small, green
        # 5 - transverse, blue
        # 6 - fusion, yellow

        #objective = torch.mean(scores[0,4]) + torch.mean(scores[0,0])
        objective = torch.mean(scores[0,4])
        objective.backward()
        
        #print("noiseTensor.grad:", noiseTensor.grad)

        #dX = noiseTensor.grad.sub(noiseTensor)
        dX = noiseTensor.grad
        #saveTensor("FeatureVisualization/dX_"+ str(i).zfill(3)+".png", dX)

        #print("dX", dX)
        #print("dx * learningRate", learningRate*dX)
        #print(noiseTensor.shape, (learningRate*dX).shape)

        #print(noiseTensor[0][0][0][0])
        with torch.no_grad():
            noiseTensor = noiseTensor.add(learningRate * dX)
 
            if(i%4==0):
                #conversion to numpy array to then use the openCV bilateral Filtering function
                noiseArray = np.asarray(noiseTensor.squeeze(0).squeeze(0).detach().cpu())
                noiseArray = cv2.bilateralFilter(noiseArray, 1, 1, 1)
      
                noiseTensor = TF.to_tensor(noiseArray).unsqueeze(0).to(device)
                noiseTensor = jitter(noiseTensor)
          
                
            #noiseAdd = torch.rand(1,1,512,512).to(device)/100
            #noiseTensor = noiseTensor + noiseAdd

        #print(noiseTensor[0][0][0][0])

        #print(noiseTensor)
        noiseTensor.requires_grad = True


        if(i% 17 ==0):
            saveTensor("FeatureVisualization/DeepDream/noise_"+ str(i).zfill(5)+".png", noiseTensor)
            #print(scores)
            imgOut = TF.to_pil_image(integerLabels.detach().cpu())
            imgOutRGB = labelsToColorMask(imgOut)
            imgOutRGB.save("FeatureVisualization/DeepDream/scores_"+ str(i).zfill(5)+".png")

            print("iteration:", i)
            for s in range(5):
                print("s mean: " , torch.mean(scores[0,s]))
            print("loss:", objective)


if __name__=="__main__":
    main()
  