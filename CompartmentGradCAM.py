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
colorMap = mpl.colormaps['turbo']

def gradCAMming(model, device):
    os.makedirs("Interpretation/Visualizations/Compartment/ActivationMaps/", exist_ok=True)

    probeDir = "Interpretation/Visualizations/Compartment/ActivationProbes/"
    #probeDir = "Interpretation/Visualizations/Compartment/ActivationProbes/artificial/"
    #probeDir = "Interpretation/Visualizations/Compartment/ActivationProbes/TestCase1/"

    clusterAssignments = pd.read_csv("Interpretation/Clustering/Compartment/clusters.csv")

    c0 = clusterAssignments.loc[clusterAssignments["Cluster"]==0]    
    c1 = clusterAssignments.loc[clusterAssignments["Cluster"]==1]  
    c2 = clusterAssignments.loc[clusterAssignments["Cluster"]==2]    
    c3 = clusterAssignments.loc[clusterAssignments["Cluster"]==3]    
    c4 = clusterAssignments.loc[clusterAssignments["Cluster"]==4]      
    c5 = clusterAssignments.loc[clusterAssignments["Cluster"]==5]    
    c6 = clusterAssignments.loc[clusterAssignments["Cluster"]==6]    
    c7 = clusterAssignments.loc[clusterAssignments["Cluster"]==7]    
    c8 = clusterAssignments.loc[clusterAssignments["Cluster"]==8]    
    c9 = clusterAssignments.loc[clusterAssignments["Cluster"]==9]    

    c0filts = c0['Filter_ID'].tolist()
    c1filts = c1['Filter_ID'].tolist()
    c2filts = c2['Filter_ID'].tolist()
    c3filts = c3['Filter_ID'].tolist()
    c4filts = c4['Filter_ID'].tolist()
    c5filts = c5['Filter_ID'].tolist()
    c6filts = c6['Filter_ID'].tolist()
    c7filts = c7['Filter_ID'].tolist()
    c8filts = c8['Filter_ID'].tolist()
    c9filts = c9['Filter_ID'].tolist()
    
    clusterList = [c0filts,c1filts,c2filts,c3filts, c4filts, c5filts, c6filts, c7filts, c8filts, c9filts]

    for probe in os.listdir(probeDir):
        if(probe.endswith(".png")):
            weightedActivationsStorage = {}

            print("Processing activation probe:", probe)
            #os.makedirs("Interpretation/Visualizations/ActivationMaps/probe_"+probe.split(".")[0], exist_ok=True)
            
            sample = Image.open(probeDir+probe).convert('L') 
            sampleTensor = TF.to_tensor(sample).to(device).unsqueeze(0)

            #tutorial on fwd hooks: https://web.stanford.edu/~nanbhas/blog/forward-hooks-pytorch/
            activations = {}
            def getActivation(name):
                #the hook signature
                def hook(model, input, output):
                    activations[name] = output.detach() 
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
            normGradsWithinLayer = False  #when 0-1, results in something resembling cluster class-combined cams??
          
            for j,layer in enumerate(layerList):
                for classNum in range(4):
                    layerID = str(j)

                    hook = layer.register_forward_hook(getActivation( layerID ))
                    bhook = layer.register_full_backward_hook(saveGradients(layerID))

                    scores  = model.forward(sampleTensor)

                    #print("scores shape", scores.shape)

                    #using summed scalar:
                    scoreScalar = torch.sum(scores[0][classNum]) 
                    scoreScalar.backward()  #backward pass on scalar value for class
                    #print("scalar:", scoreScalar, probe)
                    
                    layerActivations  = activations[layerID].squeeze()
                    #print("act min max:", layerActivations.min(), layerActivations.max(), layerActivations.mean())
                    if(normActsWithinLayer==True):
                        layerActivations = (layerActivations - layerActivations.min())/(layerActivations.max()-layerActivations.min())
                   
                    layerGradients  = gradients[layerID]
                    
                    #print("grad min max:", layerGradients.min(), layerGradients.max(), layerGradients.mean())
                    if(normGradsWithinLayer==True):
                        layerGradients = (((layerGradients - layerGradients.min())/(layerGradients.max()-layerGradients.min()))*(1 - -1)) - 1
            
                   
                    #normal GradCAM with average gradient weighting                                           
                    layerGradientsAvg = torch.mean(layerGradients, dim=(1,2))
                    layerGradientsAvg = layerGradientsAvg.unsqueeze(1).unsqueeze(2)
                    weightedActivations = torch.mul(layerGradientsAvg, layerActivations)
                

                    #save the weightedActivations for this layer for this class
                    weightedActivationsStorage[(classNum,j)] = weightedActivations #using tuples as dict key, so fun
                    
                    summedActivationsPos = torch.relu(torch.sum(weightedActivations, dim=0)) 
                    summedActivationsNeg = torch.relu(torch.sum(weightedActivations, dim=0)*-1) #inverted! get suppressive pixels
                    summedActivationsAll = torch.sum(weightedActivations, dim=0) #no relu

                    #for layer maps, these are normalized over the individual image.
                    piccyPos = minMaxNorm(summedActivationsPos)
                    piccyNeg = minMaxNorm(summedActivationsNeg)
                    piccyAll = minMaxNorm(summedActivationsAll)

                    mapType = ["positive","negative","all"]
                    for i,piccy in enumerate([piccyPos,piccyNeg,piccyAll]):

                        piccy = TF.resize(piccy.unsqueeze(0), size = (1152,2048))

                        piccy = TF.to_pil_image(piccy.cpu())
                        piccy = np.array(piccy)
                    
                        colorMap = mpl.colormaps['turbo']

                        piccy = colorMap(piccy)
                        piccy = np.uint8(piccy * 255)
                        #piccy = np.uint8(piccy)
                        #print(piccy)

                        #piccy= Image.fromarray(piccy).filter(ImageFilter.GaussianBlur(radius=2))
                        piccy= Image.fromarray(piccy)

                        os.makedirs("Interpretation/Visualizations/Compartment/GradCAM/probe_"+probe.split(".")[0]+"/LayerCAMs/CAMs/"+str(mapType[i])+"/", exist_ok=True)
                        piccy.save("Interpretation/Visualizations/Compartment/GradCAM/probe_"+probe.split(".")[0]+"/LayerCAMs/CAMs/"+str(mapType[i])+"/"+"L"+str(j)+"_"+str(classNum) + ".png")

                    hook.remove()
                    bhook.remove()

            clusterCAMs(probe, clusterList, weightedActivationsStorage, classNorm=False)
            clusterCAMs(probe, clusterList, weightedActivationsStorage, inverted=True, classNorm=False)
            

def clusterCAMs(inputImg, clusterList, weightedActivations, inverted=False, classNorm = False):
    
    print("now to make cluster CAMs")
    clusterCAMs = []

    colorMap = mpl.colormaps['turbo']
   
    for c,cluster in enumerate(clusterList):
        classCAMs = []
        for classNum in range(4):
            clusterWeightedActMaps = []
            for filt in cluster:
                layer = int(filt.split("_")[0])
                filtIndex = int(filt.split("_")[1])
                #print(layer, filtIndex)
                layerActs = weightedActivations[(classNum, layer)]
                filterWeightedActivation = layerActs[filtIndex]
                #must resize tensors!! upsample everything. bilinear is fine 
                filterWeightedActivation = TF.resize(filterWeightedActivation.unsqueeze(0), size = (1152,2048))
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

    #normalize over Clusters only, but not class
    if(classNorm==False):
        for classNum in range(4):
            miny, maxy =  clusterCAMs[:,classNum].min(),  clusterCAMs[:,classNum].max() 
            #print(miny, maxy)
            for clu in range(10):
                clusterCAMs[clu,classNum] = (clusterCAMs[clu,classNum] - miny)/(maxy-miny)

                #normalize -per- cluster instead
                #clusterCAMs[clu,classNum] = (clusterCAMs[clu,classNum] - clusterCAMs[clu,classNum].min())/(clusterCAMs[clu,classNum].max()-clusterCAMs[clu,classNum].min())
        clusterCAMsNormed = clusterCAMs
        
    else: #normalize over both clusters and class
        miny, maxy =  clusterCAMs.min(),  clusterCAMs.max() 
        #print(miny, maxy)
        clusterCAMsNormed = (clusterCAMs - miny)/(maxy-miny)
        
    
    combinedCAM = torch.sum(clusterCAMs, dim=1)

    if(inverted==False):
        os.makedirs("Interpretation/Visualizations/Compartment/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/CAMs/positive/", exist_ok=True)
    else:
        os.makedirs("Interpretation/Visualizations/Compartment/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/CAMs/negative", exist_ok=True)

    for c,cluster in enumerate(clusterList):
        for classNum in range(4):
            piccy = clusterCAMsNormed[c][classNum]

            piccy = TF.to_pil_image(piccy.cpu())
            piccy = np.array(piccy)
    
            piccy = colorMap(piccy)
            piccy = np.uint8((piccy * 255))
            piccy = Image.fromarray(piccy)
            
            if(inverted==False):
                piccy.save("Interpretation/Visualizations/Compartment/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/CAMs/positive/"+str(c)+"_"+str(classNum) + ".png")
            else:        
                piccy.save("Interpretation/Visualizations/Compartment/GradCAM/probe_"+inputImg.split(".")[0]+"/ClusterCAMs/CAMs/negative/"+str(c)+"_"+str(classNum) + ".png")


def main():
    print("Some feature visualization code.")
    device = findGPU()

    model = VeinSegmentationUNet(compartment=True).to(device)
    
    compartmentModelDir = "04.19.24_05.39PM"
    compartmentEpochStr = "164"

    model.load_state_dict(torch.load("SavedModels/Compartment/"+compartmentModelDir+"/compartmentModel_"+ compartmentEpochStr+".pt"))
    model.eval() # set to eval because some layers are set to train upon creation

    gradCAMming(model,device)

if __name__=="__main__":
    main()
  