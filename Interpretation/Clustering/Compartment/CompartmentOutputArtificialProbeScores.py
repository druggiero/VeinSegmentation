import os
import copy
from PIL import Image
import numpy as np

probeActivations = []
labels = []

activationMapDir = "../../Visualizations/Compartment/ActivationMaps/artificial"

probeNames = ["blade","auricle","sheath","background"]

imgAverages = []

outputFile = open("artificial_probe_scores.csv", "w")
outputFile.write("Filter_ID,blade_score,auricle_score,sheath_score,background_score\n")

labels = []

for p in probeNames:
    probeImgAvgs = []
    print("Loading Images for Probe: ",p)
    probeDir = activationMapDir+"/probe_"+p+"/"
    for f in os.listdir(probeDir):
        layer = probeDir + f
        if(os.path.isdir(layer) and f!="9"):
            for pic in os.listdir(layer):
                id = int(pic.split("_")[1].split(".")[0])
                id = layer.split("/")[-1]+"_"+str(id)
              
                if(p=="blade"):
                    labels.append(id)
    
                labelListIndex = labels.index(id)
          
                img = copy.deepcopy(Image.open(layer +"/"+pic).convert("L"))
                
                newSize = (512,288)          
                img = img.resize(newSize)
                imgArray = np.asarray(img)/255.0

                imgAvg = np.mean(imgArray)
                probeImgAvgs.append(imgAvg)
                probeActivations.append(imgArray)
    imgAverages.append(probeImgAvgs)    

print(len(imgAverages))

for i,l in enumerate(labels):
    outputFile.write(l+",")
    outputFile.write(str(imgAverages[0][i])+","+str(imgAverages[1][i])+","+str(imgAverages[2][i])+","+str(imgAverages[3][i]))
    outputFile.write("\n")

outputFile.close()



