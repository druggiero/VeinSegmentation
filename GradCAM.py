import torch
from Network import VeinSegmentationUNet
from PIL import Image
from Utils import *
import numpy as np
import os
import torchvision.transforms.functional as TF

import matplotlib as mpl
import pandas as pd

mpl.use("agg")
colorMap = mpl.cm.get_cmap('turbo')

outputSumCombo = False

def gradCAMming(model, device):
    os.makedirs("Interpretation/Visualizations/Vein/ActivationMaps/", exist_ok=True)

    #probeDir = "Interpretation/Visualizations/Vein/ActivationProbes/0.75_512x512/"
    #probeDir = "Interpretation/Visualizations/Vein/ActivationProbes/artificial/"
    probeDir = "Interpretation/Visualizations/Vein/ActivationProbes/TestCase/"

    clusterAssignments = pd.read_csv("Interpretation/Clustering/Vein/clusters.csv")

    c0 = clusterAssignments.loc[clusterAssignments["Cluster"]==0]    
    c1 = clusterAssignments.loc[clusterAssignments["Cluster"]==1]    

    c0filts = c0['Filter_ID'].tolist()
    c1filts = c1['Filter_ID'].tolist()

    clusterList = [c0filts,c1filts]

    for probe in os.listdir(probeDir):
            
        weightedActivationsStorage = {}
  
        if(not os.path.isdir(probe)):
            print("Processing activation probe:", probe)
            #os.makedirs("Interpretation/Visualizations/Vein/ActivationMaps/probe_"+probe.split(".")[0], exist_ok=True)
            
            sample = Image.open(probeDir+probe).convert('L') 
            sampleTensor = TF.to_tensor(sample).to(device).unsqueeze(0)

            #tutorial on fwd hooks: https://web.stanford.edu/~nanbhas/blog/forward-hooks-pytorch/
            activations = {}
            def getActivation(name):
                #the hook signature
                def hook(model, input, output):
                    activations[name] = output.detach()  #.detach() if you don't need the gradient
                return hook

            gradients = {}
            def saveGradients(name):
                def hook(model, gradIn, gradOut):
                    gradients[name] = gradOut[0].squeeze()
                return hook

            #export after upDoubs
            layerList = [model.downConv1, model.downConv2, model.downConv3,
                        model.downConv4, model.downConv5, model.upDoub1, 
                        model.upDoub2, model.upDoub3, model.upDoub4, model.out]
            #note: activation maps are rectified (after ReLu)

            normActsWithinLayer = False
            normGradsWithinLayer = False
            HiRes = False

            for j,layer in enumerate(layerList):
                for classNum in range (7):
                    layerID = str(j)

                    hook = layer.register_forward_hook(getActivation( layerID ))
                    bhook = layer.register_full_backward_hook(saveGradients(layerID))

                    model.requires_grad = True
                    scores  = model.forward(sampleTensor)

                    scoreScalar = torch.sum(scores[0][classNum])
                    scoreScalar.retain_grad = True
                    scoreScalar.backward()  #backward pass on scalar value for class

                    layerActivations  = activations[layerID].squeeze()
                    if(normActsWithinLayer==True):
                        layerActivations = (layerActivations - layerActivations.min())/(layerActivations.max()-layerActivations.min())
                   
                    layerGradients  = gradients[layerID]
                    if(normGradsWithinLayer==True):
                        layerGradients = (((layerGradients - layerGradients.min())/(layerGradients.max()-layerGradients.min()))*(1 - -1)) - 1

                    if(HiRes==False):
                        #normal GradCAM with average gradient weighting                                           
                        layerGradientsAvg = torch.mean(layerGradients, dim=(1,2))
                        layerGradientsAvg = layerGradientsAvg.unsqueeze(1).unsqueeze(2)

                        weightedActivations = torch.mul(layerGradientsAvg, layerActivations)
                    else:
                       
                        #pixel-wise gradient weighting (HiResCAM)
                        weightedActivations = torch.mul(layerGradients, layerActivations) 
                    #save the weightedActivations for this layer for this class
                    weightedActivationsStorage[(classNum,j)] = weightedActivations #using tuples as dict key, so fun
                    
                    summedActivationsPos = torch.relu(torch.sum(weightedActivations, dim=0)) 
                    summedActivationsNeg = torch.relu(torch.sum(weightedActivations, dim=0)*-1) #inverted! get suppressive pixels
                    summedActivationsAll = torch.sum(weightedActivations, dim=0) #no relu

                    #Normalization across individual Layer CAMs
                    miny, maxy =  summedActivationsPos.min(),  summedActivationsPos.max() 
                    piccyPos = (summedActivationsPos - miny)/(maxy-miny)

                    miny, maxy =  summedActivationsNeg.min(),  summedActivationsNeg.max() 
                    piccyNeg = (summedActivationsNeg - miny)/(maxy-miny)

                    miny, maxy =  summedActivationsAll.min(),  summedActivationsAll.max() 
                    piccyAll = (summedActivationsAll - miny)/(maxy-miny)
                    mapType = ["positive","negative","all"]
                    
                    for i,piccy in enumerate([piccyPos,piccyNeg,piccyAll]):

                        piccy = TF.resize(piccy.unsqueeze(0), size = (512,512))
                        piccy = TF.to_pil_image(piccy.cpu())
                        piccy = np.array(piccy)
                        #print(piccy)

                        colorMap = mpl.cm.get_cmap('turbo')

                        if(i==1):       
                            colorMap = mpl.cm.get_cmap('turbo')

                        piccy = colorMap(piccy)
                        piccy = np.uint8(piccy * 255)
                        #piccy = np.uint8(piccy)
                        
                        piccy= Image.fromarray(piccy)

                        os.makedirs("Interpretation/Visualizations/Vein/GradCAM/probe_"+probe.split(".")[0]+"/LayerCAMs/CAMs/"+str(mapType[i])+"/", exist_ok=True)
                        piccy.save("Interpretation/Visualizations/Vein/GradCAM/probe_"+probe.split(".")[0]+"/LayerCAMs/CAMs/"+str(mapType[i])+"/"+"L"+str(j)+"_"+str(classNum) + ".png")

                    hook.remove()
                    bhook.remove()

        clusterCAMs(probe, clusterList, weightedActivationsStorage, classNorm=False)
        clusterCAMs(probe, clusterList, weightedActivationsStorage, inverted=True, classNorm=False)


def clusterCAMs(inputImg, clusterList, weightedActivations, inverted=False, classNorm = True):
    
    print("Cluster CAMS:")
    clusterCAMs = []

    if(inverted):
        colorMap = mpl.cm.get_cmap('turbo')
    else:
        colorMap = mpl.cm.get_cmap('turbo')
    
    for c,cluster in enumerate(clusterList):
        classCAMs = []
        for classNum in range(7):
            clusterWeightedActMaps = []
            for filt in cluster: 
                layer = int(filt.split("_")[0])
                #if(layer!=4): #drop most compressed layer
                if(layer!=44):
                    filtIndex = int(filt.split("_")[1])
                    #print(layer, filtIndex)
                    layerActs = weightedActivations[(classNum, layer)]
                    filterWeightedActivation = layerActs[filtIndex]
                    #must resize tensors!! upsample to 512x512 for everything. bilinear is fine 
                    filterWeightedActivation = TF.resize(filterWeightedActivation.unsqueeze(0), size = (512,512))
                    clusterWeightedActMaps.append(filterWeightedActivation)

            clusterWeightedActMapsTensor = torch.cat(clusterWeightedActMaps)
            if(inverted==False):
                clusterCAM = torch.relu(torch.sum(clusterWeightedActMapsTensor, dim=0)) 
                #clusterCAM = torch.sum(clusterWeightedActMapsTensor, dim=0)
            else:
                clusterCAM = torch.relu(torch.sum(clusterWeightedActMapsTensor, dim=0)*-1) 
            classCAMs.append(clusterCAM.unsqueeze(0))
        
        classCAMs = torch.cat(classCAMs)
        
        clusterCAMs.append(classCAMs.unsqueeze(0))

    clusterCAMs = torch.cat(clusterCAMs)
    print(clusterCAMs.shape)

    #normalize over Clusters only, but not class
    if(classNorm==False):
        clusterCAMsNormed = []
        for classNum in range(7):
            miny, maxy =  clusterCAMs[:,classNum].min(),  clusterCAMs[:,classNum].max() 
            print(miny, maxy)
            for clu in range(2):
                clusterCAMs[clu,classNum] = (clusterCAMs[0,classNum] - miny)/(maxy-miny)

                #normalize -per- cluster instead
                #clusterCAMs[clu,classNum] = (clusterCAMs[clu,classNum] - clusterCAMs[clu,classNum].min())/(clusterCAMs[clu,classNum].max()-clusterCAMs[clu,classNum].min())

        clusterCAMsNormed = clusterCAMs
        
    else: #normalize over both clusters and class
        
        miny, maxy =  clusterCAMs.min(),  clusterCAMs.max() 
        print(miny, maxy)
        clusterCAMsNormed = (clusterCAMs - miny)/(maxy-miny)
          
    combinedCAM = torch.sum(clusterCAMs, dim=1)
    combinedCAMNorm = (combinedCAM - combinedCAM.min())/(combinedCAM.max()-combinedCAM.min())

    if(inverted==False):
        os.makedirs("Interpretation/Visualizations/Vein/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/CAMs/positive/", exist_ok=True)
    if(inverted):
        os.makedirs("Interpretation/Visualizations/Vein/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/CAMS/negative/", exist_ok=True)

    for c,cluster in enumerate(clusterList):
        for classNum in range(7):
            piccy = clusterCAMsNormed[c][classNum]

            piccy = TF.to_pil_image(piccy.cpu())
            piccy = np.array(piccy)
    
            piccy = colorMap(piccy)
            piccy = np.uint8((piccy * 255))
            piccy = Image.fromarray(piccy)
            
            if(inverted==False):
                piccy.save("Interpretation/Visualizations/Vein/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/CAMs/positive/"+str(c)+"_"+str(classNum) + ".png")
            else:        
                piccy.save("Interpretation/Visualizations/Vein/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/CAMS/negative/"+str(c)+"_"+str(classNum) + ".png")

        if(outputSumCombo==True):
            piccy = TF.to_pil_image(combinedCAMNorm[c].cpu())
            piccy = np.array(piccy)
            piccy = colorMap(piccy)
            piccy = np.uint8((piccy * 255))
            piccy = Image.fromarray(piccy)

            if(inverted==False):
                os.makedirs("Interpretation/Visualizations/Vein/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/Combo/positive/", exist_ok=True)
                piccy.save("Interpretation/Visualizations/Vein/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/Combo/positive/"+str(c)+"_postCAMsumCombo" + ".png")
            else:        
                os.makedirs("Interpretation/Visualizations/Vein/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/Combo/negative/", exist_ok=True)
                piccy.save("Interpretation/Visualizations/Vein/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/Combo/negative/"+str(c)+"_postCAMsumCombo" + ".png")


def main():
    print("Some feature visualization code.")
    device = findGPU()

    model = VeinSegmentationUNet().to(device)

    #0.75 scale model used for GWAS inference
    modelDir = "05.15.24_03.17PM"
    epochStr = "143"

    model.load_state_dict(torch.load("SavedModels/Vein/"+modelDir+"/veinNetModel_"+ epochStr  +".pt"))
    model.eval() # set to eval because some layers are set to train upon creation

    gradCAMming(model,device)

if __name__=="__main__":
    main()
  