import torch
from Network import VeinSegmentationUNet
from PIL import Image
import cv2
from Utils import *
import numpy as np
import os
import torchvision.transforms
import pandas as pd
import matplotlib as mpl

def main():
    print("Some feature visualization code.")
    device = findGPU()

    model = VeinSegmentationUNet(compartment=True).to(device)

    compartmentModelDir = "04.19.24_05.39PM"
    compartmentEpochStr = "164"

    model.load_state_dict(torch.load("SavedModels/Compartment/"+compartmentModelDir+"/compartmentModel_"+compartmentEpochStr+".pt"))
    model.eval() # set to eval because some layers are set to train upon creation

    clusterData = pd.read_csv("Interpretation/Clustering/Compartment/clusters.csv")

    filterCoordsCluster0 = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsCluster1 = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsCluster2 = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsCluster3 = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsCluster4 = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsCluster5 = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsCluster6 = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsCluster7 = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsCluster8 = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsCluster9 = [[],[],[],[],[],[],[],[],[],[]]


    filterCoordsP1 = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsP2 = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsP3 = [[],[],[],[],[],[],[],[],[],[]]

    filterCoordsBlack = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsWhite = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsBlade = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsSheath = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsAuricle = [[],[],[],[],[],[],[],[],[],[]]


    filterCoordsAll = [[],[],[],[],[],[],[],[],[],[]]

    #quantileThresh = 0.95
    quantileThresh = 0.98
   
    for i,row in clusterData.iterrows():
        if row["Cluster"]==0:
            filterCoordsCluster0[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))
        elif row["Cluster"]==1:
            filterCoordsCluster1[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        elif row["Cluster"]==2:
            filterCoordsCluster2[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        elif row["Cluster"]==3:
            filterCoordsCluster3[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        elif row["Cluster"]==4:
            filterCoordsCluster4[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        elif row["Cluster"]==5:
            filterCoordsCluster5[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        elif row["Cluster"]==6:
            filterCoordsCluster6[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))
        
        elif row["Cluster"]==7:
            filterCoordsCluster7[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        elif row["Cluster"]==8:
            filterCoordsCluster8[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        elif row["Cluster"]==9:
            filterCoordsCluster9[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))


        
        if row["P1_score"]>=clusterData['P1_score'].quantile(quantileThresh):
            filterCoordsP1[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))
        
        if row["P2_score"]>=clusterData['P2_score'].quantile(quantileThresh):
            filterCoordsP2[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        if row["P3_score"]>=clusterData['P3_score'].quantile(quantileThresh):
            filterCoordsP3[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        if row["background_score"]>=clusterData['background_score'].quantile(quantileThresh):
            filterCoordsWhite[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))
        if row["blade_score"]>=clusterData['blade_score'].quantile(quantileThresh):
            filterCoordsBlade[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))
        if row["sheath_score"]>=clusterData['sheath_score'].quantile(quantileThresh):
            filterCoordsSheath[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))
        if row["auricle_score"]>=clusterData['auricle_score'].quantile(quantileThresh):
            filterCoordsAuricle[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        filterCoordsAll[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

    print("P1: ", len([item for sublist in filterCoordsP1 for item in sublist]))
    print("P2: ", len([item for sublist in filterCoordsP2 for item in sublist]))
    print("P3: ", len([item for sublist in filterCoordsP3 for item in sublist]))

    ## Deep-dream style Feature Viz:
    os.makedirs("Interpretation/Visualizations/Compartment/FeatureVisualization/", exist_ok=True)

    sampPath = "Interpretation/Visualizations/beaver.png"
    sample = Image.open(sampPath).convert('L') 
    sampleTensor = TF.to_tensor(sample).to(device).unsqueeze(0)

    noiseTensor = torch.rand(1,1,512,512, requires_grad=True).to(device)
    #print("Image currently requires grad:", noiseTensor.requires_grad)

    startingOutput = model.forward(noiseTensor)
    integerLabels = collapseNetworkLogits(startingOutput[0])
    imgOut = TF.to_pil_image(integerLabels.detach().cpu())
    imgOutRGB = labelsToColorMask(imgOut)
    imgOutRGB.save("Interpretation/Visualizations/Compartment/FeatureVisualization/scores_"+ str(0).zfill(5)+".png")

    saveTensor("Interpretation/noise.png", noiseTensor)
    saveTensor("Interpretation/Visualizations/Compartment/FeatureVisualization/noise_"+ str(0).zfill(5)+".png", noiseTensor)
    #noiseTensor = sampleTensor

    #record operations on the image tensor!
    noiseTensor.requires_grad_()
    noiseTensor.retain_grad()

    print("grad:", noiseTensor.grad)

    model.requires_grad = False # needed?

    outputDir = "Interpretation/Visualizations/Compartment/FeatureVisualization/"

    #filterCoords = [[0,45,9],[0,32,2,8],[4],[4],[3],[2],[4],[3],[2]]
    #filterCoords = [[28],[2],[],[],[],[],[],[],[]]
    #filterCoords = [[],[],[],[],[],[],[],[93],[3,63]]
    #filterCoords = [[],[],[],[],[],[],[],[],[],[4]]
    #filterCoords = [[],[27],[46],[],[417],[344,9],[161],[],[],[]] #cluster 0
    #filterCoords = [[23,28,21,24,41,58,51],[2,74,40,127,116,57],[144,168,107,203],[505,323],[522,708],[5,48,75,422,116,463,105],[14],[50],[42,23],[]]     #cluster 1
    #filterCoords = [filterCoordsCluster1[0],[],[],[],[],[],[],[],[]]



    #individual filter on layer 0
    #filterCoords = [[0],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #individual filter on layer 1
    #filterCoords = [[],[24],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #individual filter on layer 2
    #filterCoords = [[],[],[30],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #individual filter on layer 3
    #filterCoords = [[],[],[],[265],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #individual filter on layer 4
    #filterCoords = [[],[],[],[],[35],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #individual filter on layer 5
    #filterCoords = [[],[],[],[],[],[310],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #individual filter on layer 6
    #filterCoords = [[],[],[],[],[],[],[60],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #individual filter on layer 7
    #filterCoords = [[],[],[],[],[],[],[],[64],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #individual filter on layer 8
    #filterCoords = [[],[],[],[],[],[],[],[],[42]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    
    #first layer, full model
    #filterCoords = [filterCoordsAll[0],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 1, scalingPeriod = 15)

    #first layer, cluster 0
    #filterCoords = [filterCoordsCluster0[0],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 1, scalingPeriod = 15)

    #didn't really work...
    #first layer, cluster 1
    #filterCoords = [filterCoordsCluster1[0],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 1, scalingPeriod = 15)

    #second layer, full model
    #filterCoords = [[],filterCoordsAll[1],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 1, scalingPeriod = 15)

    #3rd layer, full model
    #filterCoords = [[],[],filterCoordsAll[2],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 1, scalingPeriod = 15)

    #4th layer, full model
    #filterCoords = [[],[],[],filterCoordsAll[3],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 1, scalingPeriod = 15)

    #5th layer, full model
    #filterCoords = [[],[],[],[],filterCoordsAll[4],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 1, scalingPeriod = 15)

    #6th layer, full model
    #filterCoords = [[],[],[],[],[],filterCoordsAll[5],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 1, scalingPeriod = 15)

    #7th layer, full model
    #filterCoords = [[],[],[],[],[],[],filterCoordsAll[6],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, filterCoords=filterCoords, learningRate = 1, scalingPeriod = 15)

    '''cluster exploration:'''
    #all layers combined, cluster0
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/0", filterCoords=filterCoordsCluster0, learningRate = 0.2, scalingPeriod = 15)

    #all layers combined, cluster1
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/1", filterCoords=filterCoordsCluster1, learningRate = 0.2, scalingPeriod = 15)

    #all layers combined, cluster2
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/2", filterCoords=filterCoordsCluster2, learningRate = 0.2, scalingPeriod = 15)

    #all layers combined, cluster3
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/3", filterCoords=filterCoordsCluster3, learningRate = 0.2, scalingPeriod = 15)

    #all layers combined, cluster4
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/4", filterCoords=filterCoordsCluster4, learningRate = 0.2, scalingPeriod = 15)

    #all layers combined, cluster5
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/5", filterCoords=filterCoordsCluster5, learningRate = 0.2, scalingPeriod = 15)

    #all layers combined, cluster6
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/6", filterCoords=filterCoordsCluster6, learningRate = 0.2, scalingPeriod = 15)

    #all layers combined, cluster7
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/7", filterCoords=filterCoordsCluster7, learningRate = 0.2, scalingPeriod = 15)

    #all layers combined, cluster8
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/8", filterCoords=filterCoordsCluster8, learningRate = 0.2, scalingPeriod = 15)

    #all layers combined, cluster9
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/9", filterCoords=filterCoordsCluster9, learningRate = 0.2, scalingPeriod = 15)


    #all layers combined, fullModel
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Clusters/FullModel", filterCoords=filterCoordsAll, learningRate = 0.2, scalingPeriod = 15)

    '''next: get combos from filters with high scores for each probe'''
    #all layers with high scores for P1
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/P1",  filterCoords=filterCoordsP1, learningRate = 4, scalingPeriod = 15)

    #all layers with high scores for P2
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/P2", filterCoords=filterCoordsP2, learningRate = 4, scalingPeriod = 15)

    #all layers with high scores for P3
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/P3", filterCoords=filterCoordsP3, learningRate = 0.2, scalingPeriod = 15)
     
   
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/Background", filterCoords=filterCoordsWhite, learningRate = 0.2, scalingPeriod = 15)
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/Blade", filterCoords=filterCoordsBlade, learningRate = 0.2, scalingPeriod = 15)
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/Sheath", filterCoords=filterCoordsSheath, learningRate = 0.2, scalingPeriod = 15)
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/Auricle", filterCoords=filterCoordsAuricle, learningRate = 0.2, scalingPeriod = 15)

    #output layers?

    #filterCoords = [[],[],[],[],[],[],[],[],[],[0]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/OutputLayers/Blade", filterCoords=filterCoords, learningRate = 12, scalingPeriod = 15)

    #filterCoords = [[],[],[],[],[],[],[],[],[],[1]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/OutputLayers/Auricle", filterCoords=filterCoords, learningRate = 12, scalingPeriod = 15)

    #filterCoords = [[],[],[],[],[],[],[],[],[],[2]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/OutputLayers/Sheath", filterCoords=filterCoords, learningRate = 12, scalingPeriod = 15)

    #filterCoords = [[],[],[],[],[],[],[],[],[],[3]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/OutputLayers/Background", filterCoords=filterCoords, learningRate = 12, scalingPeriod = 15)

  

def deepDream(model, device, noiseTensor, outputDir, filterCoords, learningRate, scalingPeriod, scalingFactor = 1.05):
    
    os.makedirs(outputDir, exist_ok=True)
    jitter = torchvision.transforms.ColorJitter(brightness=0.08, contrast=0.1)

    activations = {}
    def getActivation(name):
        #the hook signature
        def hook(model, input, output):
            #activations[name] = output.detach()  #.detach() if you don't need the gradient
            activations[name] = output
        return hook
    
    
    bestObjective = float('-inf')

    for i in range(1,600):
    #for i in range(1,2000): 
        
        layerList = [model.downConv1, model.downConv2, model.downConv3,
                model.downConv4, model.downConv5, model.upDoub1, 
                model.upDoub2, model.upDoub3, model.upDoub4, model.out]
        
        '''
        layerList = [model.downConv1, model.downConv2, model.downConv3,
        model.downConv4, model.downConv5, model.upDoub1, 
        model.upDoub2, model.upDoub3, model.upDoub4]
        '''

        filterActivations = []

        for j,layer in enumerate(layerList):
            hook = layer.register_forward_hook(getActivation('comp'))

            scores = model.forward(noiseTensor)
            integerLabels = collapseNetworkLogits(scores[0])

            layerActivations = activations['comp']

            if(len(filterCoords[j])>0):
                filters = filterCoords[j]

                '''
                for i in range(layerActivations.shape[1]):
                    outy =  TF.to_pil_image(layerActivations[0][i].cpu())
                '''

                for f in filters:
                    filt = layerActivations[0][f]
                    filt.requires_grad_()
                    filterActivations.append(filt)

            hook.remove()

        #have better way of direct indexing into filterActivations that retains the layer structure...
        #objective = torch.mean(filterActivations[0])

        '''for objective function combinding multiple intermediate filters'''
        objective = 0
        for d in filterActivations:
            objective = objective + torch.mean(d)

        #print(objective)
        objective.backward(inputs=noiseTensor)


        if(objective>bestObjective and i>10):
            bestObjective = objective
            bestImageIteration = i
            bestImage = noiseTensor
            bestImageScore = integerLabels
        
        #print("noiseTensor.grad:", noiseTensor.grad)

        #dX = noiseTensor.grad.sub(noiseTensor)
        #print("Image currently requires grad:", noiseTensor.requires_grad)
        dX = noiseTensor.grad
        #print("dX",dX)
        #saveTensor("Interpretation/dX_"+ str(i).zfill(3)+".png", dX)

        #print("dX", dX)
        #print("dx * learningRate", learningRate*dX)
        #print(noiseTensor.shape, (learningRate*dX).shape)

        #print(noiseTensor[0][0][0][0])

        if(i% 19 == 0):
            saveTensor(outputDir+"/noise_"+ str(i).zfill(5)+".png", noiseTensor)
            #print(scores)
            imgOut = TF.to_pil_image(integerLabels.detach().cpu())
            imgOutRGB = labelsToCompartmentMask(imgOut)
            imgOutRGB.save(outputDir+"/scores_"+ str(i).zfill(5)+".png")

            print("iteration:", i)
            print("LR:", learningRate)
            print("score:", objective)


        with torch.no_grad():
            noiseTensor = noiseTensor.add(learningRate * dX)
 
            if(i%1==0):
                #conversion to numpy array to then use the openCV bilateral Filtering function
                noiseArray = np.asarray(noiseTensor.squeeze(0).squeeze(0).detach().cpu())
                noiseArray = cv2.bilateralFilter(noiseArray, 1, 1, 1)
                

                if(i%scalingPeriod==0): #scaling regularization
                    dim = (int(noiseArray.shape[1]*scalingFactor), int(noiseArray.shape[0]*scalingFactor))
                    noiseArray = cv2.resize(noiseArray,dim,interpolation = cv2.INTER_AREA)
                    center = noiseArray.shape
                    s = 512
                    x = center[1]/2 -s/2
                    y = center[0]/2 -s/2

                    noiseArray = noiseArray[int(y):int(y+s), int(x):int(x+s)]
                    #print(noiseArray.shape)
                    
                noiseTensor = TF.to_tensor(noiseArray).unsqueeze(0).to(device)
                noiseTensor = jitter(noiseTensor)         
                
            #noiseAdd = torch.rand(1,1,512,512).to(device)/100
            #noiseTensor = noiseTensor + noiseAdd

        #print(noiseTensor[0][0][0][0])

        #print(noiseTensor)
        noiseTensor.requires_grad = True

        
        if(i%19==0):
            learningRate = learningRate - (learningRate/90)
         

    print("Best Image Iteration: ", bestImageIteration, " Best Objective Score:", bestObjective)
    saveTensor(outputDir +"/bestImage_"+ str(bestImageIteration).zfill(5)+".png", bestImage)
    imgOut = TF.to_pil_image(bestImageScore.detach().cpu())
    imgOutRGB = labelsToCompartmentMask(imgOut)
    imgOutRGB.save(outputDir +"/bestImageScore_"+ str(bestImageIteration).zfill(5)+".png")
    
    #cc = torchvision.transforms.CenterCrop(512)
    cc = torchvision.transforms.CenterCrop(256)
    #saveTensor(outputDir + "/bestImageCrop_"+ str(bestImageIteration).zfill(5)+".png", cc(bestImage))
    imgOut = TF.to_pil_image(cc(bestImageScore).detach().cpu())
    imgOutRGB = labelsToCompartmentMask(imgOut)
    #imgOutRGB.save(outputDir + "/bestImageCropScore_"+ str(bestImageIteration).zfill(5)+".png")
    


if __name__=="__main__":
    main() 