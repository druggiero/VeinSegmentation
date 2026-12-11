import torch
from Network import VeinSegmentationUNet
from PIL import Image
from Utils import *
import numpy as np
import os
import torchvision.transforms.functional as TF
import matplotlib as mpl

artificial = False

def activationMapping(model, device):
    os.makedirs("Interpretation/Visualizations/Compartment/ActivationMaps/", exist_ok=True)

    if(artificial==False):
        probeDir = "Interpretation/Visualizations/Compartment/ActivationProbes/"
    else:
        probeDir = "Interpretation/Visualizations/Compartment/ActivationProbes/artificial/"

    mpl.use("agg")

    for probe in os.listdir(probeDir):
        if(not os.path.isdir(probeDir+probe)):
            print("Processing activation probe:", probe)
            
            os.makedirs("Interpretation/Visualizations/Compartment/ActivationMaps/probe_"+probe.split(".")[0], exist_ok=True)
    
            sample = Image.open(probeDir+probe).convert('L') 
            sampleTensor = TF.to_tensor(sample).to(device).unsqueeze(0)

            #do activation mapping here...

            #tutorial on fwd hooks: https://web.stanford.edu/~nanbhas/blog/forward-hooks-pytorch/
            activations = {}
            def getActivation(name):
                #the hook signature
                def hook(model, input, output):
                    activations[name] = output.detach()  #.detach() if you don't need the gradient
                return hook

            #export after upDoubs
            layerList = [model.downConv1, model.downConv2, model.downConv3,
                        model.downConv4, model.downConv5, model.upDoub1, 
                        model.upDoub2, model.upDoub3, model.upDoub4, model.out]

            #can use this code to normalize activations over entire network and not just over each layer...
            '''
            netMin = 1000
            netMax = 0
            for j,layer in enumerate(layerList):
                hook = layer.register_forward_hook(getActivation('comp'))
                scores  = model.forward(sampleTensor)
                dcopy = activations['comp']
                #min-max normalize between 0-1
                miny, maxy =  dcopy[0].min(), dcopy[0].max() 
                if(miny<netMin):
                    netMin = miny
                if(maxy>netMax):
                    netMax = maxy
                hook.remove()
            '''

            with torch.no_grad():
                for j,layer in enumerate(layerList):
            
                    hook = layer.register_forward_hook(getActivation('comp'))

                    scores  = model.forward(sampleTensor)
                    integerLabels = collapseNetworkLogits(scores[0])
                    imgOutRGB = labelsToCompartmentMask(TF.to_pil_image(integerLabels.detach().cpu()))
                    imgOutRGB.save("Interpretation/Visualizations/Compartment/ActivationMaps/output_"+probe)

                    mpl.use("agg")
                    #colorMap = mpl.cm.get_cmap('viridis')
                    #colorMap = mpl.cm.get_cmap('gray')

                    dcopy = activations['comp']
                    print(dcopy.shape[1])

                    #min-max normalize between 0-1
                    #note that this normalization is calculated over all maps in the *layer*, not entire network

                    miny, maxy =  dcopy[0].min(), dcopy[0].max() 
                    normalizedMap = (dcopy[0] - miny)/((maxy-miny).clamp(min=1e-8))
                                        
                    os.makedirs("Interpretation/Visualizations/Compartment/ActivationMaps/probe_"+probe.split(".")[0]+"/"+str(j), exist_ok=True)

                    for i in range(dcopy.shape[1]):
                        outy =  TF.to_pil_image(normalizedMap[i].cpu())
                        #if outputting a colormapped image (like viridis): 
                        #outy = np.array(outy)
                        #outy = colorMap(outy)
                        #outy = np.uint8(outy * 255)
                        #outy = Image.fromarray(outy)
                        outy.save("Interpretation/Visualizations/Compartment/ActivationMaps/probe_"+probe.split(".")[0]+"/"+str(j)+"/"+str(j)+"_"+str(i).zfill(4) + ".png")
                        
                    hook.remove()

def main():
    print("Activation Mapping for Compartment Model.")
    device = findGPU()

    model = VeinSegmentationUNet(compartment=True).to(device)
    
    compartmentModelDir = "04.19.24_05.39PM"
    compartmentEpochStr = "164"

    model.load_state_dict(torch.load("SavedModels/Compartment/"+compartmentModelDir+"/compartmentModel_"+ compartmentEpochStr+".pt", map_location=device))
    model.eval() # set to eval because some layers are set to train upon creation

    activationMapping(model,device)

if __name__=="__main__":
    main()  