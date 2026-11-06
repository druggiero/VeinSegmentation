import torch
from Network import VeinSegmentationUNet
from PIL import Image
import cv2
from Utils import *
import numpy as np
import os
import torchvision.transforms
import pandas as pd
import torch.nn.functional

import matplotlib as mpl


def main():
    print("Deep feature visualization code.")
    device = findGPU()
    model = VeinSegmentationUNet().to(device)

    #0.75 scale model used for GWAS inference
    modelDir = "05.15.24_03.17PM"
    epochStr = "143"

    model.load_state_dict(torch.load("SavedModels/Vein/"+modelDir+"/veinNetModel_"+ epochStr  +".pt"))
    model.eval() # set to eval because some layers are set to train upon creation

    clusterData = pd.read_csv("Interpretation/Clustering/Vein/clusters.csv")

    filterCoordsCluster0 = [[],[],[],[],[],[],[],[],[]]
    filterCoordsCluster1 = [[],[],[],[],[],[],[],[],[]]

    filterCoordsP1 = [[],[],[],[],[],[],[],[],[]]
    filterCoordsP2 = [[],[],[],[],[],[],[],[],[]]
    filterCoordsP3 = [[],[],[],[],[],[],[],[],[]]
    filterCoordsP4 = [[],[],[],[],[],[],[],[],[]]
    filterCoordsP5 = [[],[],[],[],[],[],[],[],[]]


    filterCoordsLateral = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsSmall = [[],[],[],[],[],[],[],[],[],[]]
    filterCoordsIntermediate = [[],[],[],[],[],[],[],[],[],[]]

    filterCoordsAll = [[],[],[],[],[],[],[],[],[]]

    quantileThresh = 0.98
   
    for i,row in clusterData.iterrows():
        if row["Cluster"]==0:
            filterCoordsCluster0[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))
        elif row["Cluster"]==1:
            filterCoordsCluster1[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))
        
        if row["P1_score"]>=clusterData['P1_score'].quantile(quantileThresh):
            filterCoordsP1[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))
        
        if row["P2_score"]>=clusterData['P2_score'].quantile(quantileThresh):
            filterCoordsP2[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        if row["P3_score"]>=clusterData['P3_score'].quantile(quantileThresh):
            filterCoordsP3[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        if row["P4_score"]>=clusterData['P4_score'].quantile(quantileThresh):
            filterCoordsP4[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))
        
        if row["P5_score"]>=clusterData['P5_score'].quantile(quantileThresh):
            filterCoordsP5[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        if row["lateral_score"]>=clusterData['lateral_score'].quantile(quantileThresh):
            filterCoordsLateral[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        if row["small_score"]>=clusterData['small_score'].quantile(quantileThresh):
            filterCoordsSmall[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))

        if row["intermediate_score"]>=clusterData['intermediate_score'].quantile(quantileThresh):
            filterCoordsIntermediate[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))


        filterCoordsAll[int(row["Layer"])].append(int(row["Filter_ID"].split("_")[1]))


    print("C0: ", len([item for sublist in filterCoordsCluster0 for item in sublist]))

    print("P1: ", len([item for sublist in filterCoordsP1 for item in sublist]))
    print("P2: ", len([item for sublist in filterCoordsP2 for item in sublist]))
    print("P3: ", len([item for sublist in filterCoordsP3 for item in sublist]))
    print("P4: ", len([item for sublist in filterCoordsP4 for item in sublist]))
    print("P5: ", len([item for sublist in filterCoordsP5 for item in sublist]))

    ## Deep-dream style Feature Viz:
    os.makedirs("Interpretation/Visualizations/Vein/FeatureVisualization/", exist_ok=True)

    sampPath = "Interpretation/Visualizations/beaver.png"
    sample = Image.open(sampPath).convert('L') 
    sampleTensor = TF.to_tensor(sample).to(device).unsqueeze(0)

    noiseTensor = torch.rand(1,1,512,512, requires_grad=True).to(device)
    #print("Image currently requires grad:", noiseTensor.requires_grad)

    startingOutput = model.forward(noiseTensor)
    integerLabels = collapseNetworkProbs(startingOutput[0])
    imgOut = TF.to_pil_image(integerLabels.detach().cpu())
    imgOutRGB = labelsToColorMask(imgOut)
    imgOutRGB.save("Interpretation/Visualizations/Vein/FeatureVisualization/scores_"+ str(0).zfill(5)+".png")

    saveTensor("Interpretation/Visualizations/noise.png", noiseTensor)
    saveTensor("Interpretation/Visualizations/Vein/FeatureVisualization/noise_"+ str(0).zfill(5)+".png", noiseTensor)
    #noiseTensor = sampleTensor

    #record operations on the image tensor!
    noiseTensor.requires_grad_()
    noiseTensor.retain_grad()

    print("grad:", noiseTensor.grad)

    model.requires_grad = False # needed?

    outputDir = "Interpretation/Visualizations/Vein/FeatureVisualization/"

    #filterCoords = [[0,45,9],[0,32,2,8],[4],[4],[3],[2],[4],[3],[2]]
    #filterCoords = [[28],[2],[],[],[],[],[],[],[]]
    #filterCoords = [[],[],[],[],[],[],[],[93],[3,63]]
    #filterCoords = [[],[],[],[],[],[],[],[],[],[4]]
    #filterCoords = [[],[27],[46],[],[417],[344,9],[161],[],[],[]] #cluster 0
    #filterCoords = [[23,28,21,24,41,58,51],[2,74,40,127,116,57],[144,168,107,203],[505,323],[522,708],[5,48,75,422,116,463,105],[14],[50],[42,23],[]]     #cluster 1
    #filterCoords = [filterCoordsCluster1[0],[],[],[],[],[],[],[],[]]


    #individual filter on layer 0
    #filterCoords = [[0],[],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Individual/0_0/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    
    #additional layer 0 filts...
    #filterCoords = [[57],[],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Individual/0_57/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    
    #filterCoords = [[28],[],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Individual/0_28/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    
    #filterCoords = [[42],[],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Individual/0_42/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    
    #filterCoords = [[44],[],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Individual/0_44/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)


    #individual filter on layer 1
    #filterCoords = [[],[24],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/1_24/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #additional layer 1 filts...

    #filterCoords = [[],[2],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/1_2/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[16],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/1_16/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[60],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/1_60/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[36],[],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/1_36/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #individual filter on layer 2
    #filterCoords = [[],[],[30],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/2_30/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    
    #additional filters from layer 2...
    #filterCoords = [[],[],[50],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/2_50/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[191],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/2_191/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[126],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/2_126/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[37],[],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/2_37/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)


    #individual filter on layer 3
    #filterCoords = [[],[],[],[265],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/3_265/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[82],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/3_82/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[106],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/3_106/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[266],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/3_266/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[420],[],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/3_420/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)


    #individual filter on layer 4
    #filterCoords = [[],[],[],[],[35],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/4_35/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[],[80],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/4_80/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[],[68],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/4_68/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[],[202],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/4_202/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[],[461],[],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/4_461/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)


    #individual filter on layer 5
    #filterCoords = [[],[],[],[],[],[310],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/5_310/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[],[],[292],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/5_292/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[],[],[44],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/5_44/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[],[],[420],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/5_420/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[],[],[356],[],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/5_356/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)


    #individual filter on layer 6
    #filterCoords = [[],[],[],[],[],[],[77],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/6_77/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[],[],[],[87],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/6_87/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[],[],[],[75],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/6_75/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[],[],[],[205],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/6_205/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[],[],[],[224],[],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/6_224/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)


    #individual filter on layer 7
    #filterCoords = [[],[],[],[],[],[],[],[64],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/7_64/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[],[],[],[],[44],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/7_44/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[],[],[],[],[93],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/7_93/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[],[],[],[],[37],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/7_37/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)
    #filterCoords = [[],[],[],[],[],[],[],[42],[],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/7_42/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #individual filter on layer 8
    #filterCoords = [[],[],[],[],[],[],[],[],[42],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/8_42/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[],[],[],[],[],[5],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/8_5/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[],[],[],[],[],[63],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/8_63/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[],[],[],[],[],[12],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/8_12/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    #filterCoords = [[],[],[],[],[],[],[],[],[55],[]]
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Individual/8_55/", filterCoords=filterCoords, learningRate = 25, scalingPeriod = 18)

    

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
    deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/0", filterCoords=filterCoordsCluster0, learningRate = 0.2, scalingPeriod = 15)

    #all layers combined, cluster1
    deepDream(model, device=device, noiseTensor=noiseTensor, outputDir=outputDir+"/Clusters/1", filterCoords=filterCoordsCluster1, learningRate = 0.2, scalingPeriod = 15)

    #all layers combined, fullModel
    #deepDream(model, device=device, noiseTensor=noiseTensor,outputDir=outputDir+"/Clusters/FullModel", filterCoords=filterCoordsAll, learningRate = 0.2, scalingPeriod = 15)

    '''next: get combos from filters with high scores for each probe'''
    #all filters with high scores for P1
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/P1",  filterCoords=filterCoordsP1, learningRate = 0.2, scalingPeriod = 15)

    #all filters with high scores for P2
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/P2", filterCoords=filterCoordsP2, learningRate = 0.2, scalingPeriod = 15)

    #all filters with high scores for P3
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/P3", filterCoords=filterCoordsP3, learningRate = 0.2, scalingPeriod = 15)

    #all filters with high scores for P4
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/P4", filterCoords=filterCoordsP4, learningRate = 0.2, scalingPeriod = 15)

    #all filters with high scores for P5
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/P5", filterCoords=filterCoordsP5, learningRate = 0.2, scalingPeriod = 15)

    '''nix code perhaps'''
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/Black", filterCoords=filterCoordsBlack, learningRate = 0.2, scalingPeriod = 15)
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/White", filterCoords=filterCoordsWhite, learningRate = 0.2, scalingPeriod = 15)
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/Stripes_H", filterCoords=filterCoordsHStripes, learningRate = 0.2, scalingPeriod = 15)
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/Stripes_V", filterCoords=filterCoordsVStripes, learningRate = 0.2, scalingPeriod = 15)

    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/Lateral", filterCoords=filterCoordsLateral, learningRate = 0.2, scalingPeriod = 15)
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/Small", filterCoords=filterCoordsSmall, learningRate = 0.2, scalingPeriod = 15)
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/ProbeScoreFilters/Intermediate", filterCoords=filterCoordsIntermediate, learningRate = 0.2, scalingPeriod = 15)

    
    '''class output layer'''
    #filterCoords = [[],[],[],[],[],[],[],[],[],[0]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/OutputLayers/NotVein", filterCoords=filterCoords, learningRate = 10, scalingPeriod = 15)

    #filterCoords = [[],[],[],[],[],[],[],[],[],[1]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/OutputLayers/NotLeaf", filterCoords=filterCoords, learningRate = 10, scalingPeriod = 15)

    #filterCoords = [[],[],[],[],[],[],[],[],[],[2]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/OutputLayers/Lateral", filterCoords=filterCoords, learningRate = 10, scalingPeriod = 15)

    #filterCoords = [[],[],[],[],[],[],[],[],[],[3]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/OutputLayers/Intermediate", filterCoords=filterCoords, learningRate = 10, scalingPeriod = 15)

    #filterCoords = [[],[],[],[],[],[],[],[],[],[4]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/OutputLayers/Small", filterCoords=filterCoords, learningRate = 10, scalingPeriod = 15)

    #filterCoords = [[],[],[],[],[],[],[],[],[],[5]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/OutputLayers/Transverse", filterCoords=filterCoords, learningRate = 10, scalingPeriod = 15)

    #filterCoords = [[],[],[],[],[],[],[],[],[],[6]]
    #deepDream(model, device=device, noiseTensor=noiseTensor, outputDir = outputDir+"/OutputLayers/Fusion/", filterCoords=filterCoords, learningRate = 10, scalingPeriod = 15)


def deepDream(model, device, noiseTensor, outputDir, filterCoords, learningRate, scalingPeriod, scalingFactor = 1.05, addRelu = False):
    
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
 
        filterActivations = []

        for j,layer in enumerate(layerList):
            if(j<9):
                hook = layer.register_forward_hook(getActivation('comp'))

                scores = model.forward(noiseTensor)
                integerLabels = collapseNetworkProbs(scores[0])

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

        '''for objective function combining multiple intermediate filters'''
        objective = 0
        for d in filterActivations:
            if(addRelu):
                objective = objective + torch.mean(torch.nn.functional.relu(d))
            else:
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
            imgOutRGB = labelsToColorMask(imgOut)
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
    imgOutRGB = labelsToColorMask(imgOut)
    imgOutRGB.save(outputDir +"/bestImageScore_"+ str(bestImageIteration).zfill(5)+".png")
    
    #cc = torchvision.transforms.CenterCrop(512)
    '''
    cc = torchvision.transforms.CenterCrop(256)
    saveTensor(outputDir + "/bestImageCrop_"+ str(bestImageIteration).zfill(5)+".png", cc(bestImage))
    imgOut = TF.to_pil_image(cc(bestImageScore).detach().cpu())
    imgOutRGB = labelsToColorMask(imgOut)
    imgOutRGB.save(outputDir + "/bestImageCropScore_"+ str(bestImageIteration).zfill(5)+".png")
    '''

if __name__=="__main__":
    main() 