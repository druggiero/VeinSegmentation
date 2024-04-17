#goes through inference files and either deletes or renames the old versions of inference output files

import os

imageList = []

modelDir = "07.21.23_09.30PM"
epochStr = "074"
   

dataDirectory = "C:\\Users\\CornEnthusiast\\Box\\LeafImages\\Scans"
for family in os.listdir(dataDirectory):
    for file in os.listdir(dataDirectory + "\\" + family):
        if(file.endswith(".png")):
            imageList.append(dataDirectory + "\\" + family + "\\" + file)


outputDirectory = "C:\\Users\\CornEnthusiast\\Box\\LeafImages\\OutputMasks"
outputDirectory += "\\"  + modelDir+"_"+epochStr


for i, inImg in enumerate(imageList):

    
    imgName = inImg.split("\\")[-1].split(".")[0]
    family = imgName.split("_")[0]

    compartmentImage = outputDirectory +"/"+ family+"/"+ imgName+"_compartments.png"

    phenoFile = outputDirectory + "/" + family + "/" + imgName +"_phenotyping.csv"

    #if os.path.exists(phenoFile):
        #os.remove(phenoFile)

    
    if os.path.exists(compartmentImage ):
        print(inImg)
        #os.rename(compartmentImage,  outputDirectory +"/"+ family+"/"+ imgName+"_compartments_LAST_VERSION.png")
        os.remove(compartmentImage)
    
        