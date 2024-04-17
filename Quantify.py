#Run Mask Quantification on all collected Masks
import os
import cv2
import numpy as np
import torch
import tqdm
from Utils import *
import pandas as pd

def main():
    maskQuantifier = MaskQuantifier()
  
    #modelDir = "02.28.23_03.35PM_082"

    modelDir = "07.21.23_09.30PM_074"

    maskDirectory = "C:/Users/CornEnthusiast/Box/LeafImages/OutputMasks"

    maskList = []
    
    pixCountsTest = maskQuantifier.countClassPixels("classCols.png","compartmentCols.png")

    familyDF = pd.read_csv("Families.csv")

    for family in os.listdir(maskDirectory + "/" + modelDir):
        for file in os.listdir(maskDirectory + "/" + modelDir + "/" + family):
            if(file.endswith("a.png") or file.endswith("b.png") or file.endswith("c.png")):
                maskList.append(maskDirectory + "/" + modelDir +"/" + family + "/" + file)
    

    for i,mask in enumerate(maskList):
        imgName = os.path.split(mask)[-1].split(".")[0]
        print(imgName)
        family,leaf,half = imgName.split("_")
       

        try:
            compartmentMask = os.path.split(mask)[0]+"/"+imgName+"_compartments.png"
        except:
            compartmentMask = None

        phenoFile = os.path.split(mask)[0]+"/"+imgName+"_phenotyping.csv"
        familyInfo = familyDF[familyDF["ID"] == "DR-"+family]

        try:
            ear = familyInfo["Ear"].values[0]
            wiDivName = familyInfo["WiDivName"].values[0]
            year = str(familyInfo["DatePlanted"].values[0].split("/")[-1])
        except:
            ear = ""
            wiDivName = ""
            year = ""

        if(pd.isnull(wiDivName)):
            wiDivName = ''


        if (os.path.isfile(phenoFile)==False):
            o = open(phenoFile, "w")
            o.write("Family, Leaf, Half, WiDivName, Ear, Year,"+
                    "VeinPix/LeafPix_Img, VeinPix/LeafPix_Blade, VeinPix/LeafPix_Sheath," +
                    "LateralPix/LeafPix_Img, LateralPix/LeafPix_Blade, LateralPix/LeafPix_Sheath,"+
                    "IntermediatePix/LeafPix_Img, IntermediatePix/LeafPix_Blade, IntermediatePix/LeafPix_Sheath,"+
                    "SmallPix/LeafPix_Img,  SmallPix/LeafPix_Blade,  SmallPix/LeafPix_Sheath,"+
                    "FusionPix/LeafPix_Img, FusionPix/LeafPix_Blade, FusionPix/LeafPix_Sheath,"+
                    "TransversePix/LeafPix_Img, TransversePix/LeafPix_Blade, TransversePix/LeafPix_Sheath \n")
 
        

            print("Now processing:", imgName) 

            pixCnts= maskQuantifier.countClassPixels(mask, compartmentMask)
            pixCntsImage = pixCnts[0]
            pixCntsBlade = pixCnts[1]
            pixCntsSheath = pixCnts[2]
            pixCntsAuricle = pixCnts[3]
     
            totalLeafPixelsImage = pixCntsImage["Not Vein"] + pixCntsImage["Lateral"] + pixCntsImage["Primary Intermediate"] +pixCntsImage["Small"] + pixCntsImage["Transverse"] +pixCntsImage["Fusion"]
            totalVeinPixelsImage = pixCntsImage["Lateral"] + pixCntsImage["Primary Intermediate"] + pixCntsImage["Small"] + pixCntsImage["Transverse"] + pixCntsImage["Fusion"]
            
            totalPixelsImage = pixCntsImage["Not Leaf"] +  totalLeafPixelsImage

            generalVeinDensityImage = totalVeinPixelsImage/ totalLeafPixelsImage
            lateralOverLeafImage = pixCntsImage["Lateral"]/  totalLeafPixelsImage
            intermediateOverLeafImage = pixCntsImage["Primary Intermediate"]  /  totalLeafPixelsImage         
            smallOverLeafImage = pixCntsImage["Small"]/ totalLeafPixelsImage                    
            fusionOverLeafImage = pixCntsImage["Fusion"]/ totalLeafPixelsImage   
            fusionOverSmallImage = pixCntsImage["Fusion"]/pixCntsImage["Small"]        
            transverseOverLeafImage = pixCntsImage["Transverse"]/ totalLeafPixelsImage 

            #calculating pixel counts for blade compartment
            totalLeafPixelsBlade = pixCntsBlade["Not Vein"] + pixCntsBlade["Lateral"] + pixCntsBlade["Primary Intermediate"] +pixCntsBlade["Small"] +pixCntsBlade["Transverse"] +pixCntsBlade["Fusion"]
            totalVeinPixelsBlade = pixCntsBlade["Lateral"] + pixCntsBlade["Primary Intermediate"] + pixCntsBlade["Small"] + pixCntsBlade["Transverse"] + pixCntsBlade["Fusion"]

            if totalLeafPixelsBlade == 0:
                generalVeinDensityBlade = 0
                lateralOverLeafBlade = 0
                intermediateOverLeafBlade = 0
                smallOverLeafBlade = 0
                fusionOverLeafBlade = 0
                transverseOverLeafBlade = 0
            else:
                generalVeinDensityBlade = totalVeinPixelsBlade/totalLeafPixelsBlade
                lateralOverLeafBlade = pixCntsBlade["Lateral"]/totalLeafPixelsBlade
                intermediateOverLeafBlade = pixCntsBlade["Primary Intermediate"]/totalLeafPixelsBlade
                smallOverLeafBlade = pixCntsBlade["Small"]/totalLeafPixelsBlade
                fusionOverLeafBlade = pixCntsBlade["Fusion"]/totalLeafPixelsBlade
                transverseOverLeafBlade = pixCntsBlade["Transverse"]/totalLeafPixelsBlade
 
               
           
            #calculating pixel counts for sheath compartment
            #FOR NOW THIS INCLUDES AURICLE PIXELS
            totalLeafPixelsSheath = pixCntsSheath["Not Vein"] + pixCntsSheath["Lateral"] + pixCntsSheath["Primary Intermediate"] +pixCntsSheath["Small"] +pixCntsSheath["Transverse"] +pixCntsSheath["Fusion"]
            totalVeinPixelsSheath = pixCntsSheath["Lateral"] + pixCntsSheath["Primary Intermediate"] + pixCntsSheath["Small"] + pixCntsSheath["Transverse"] + pixCntsSheath["Fusion"]

            totalLeafPixelsAuricle = pixCntsAuricle["Not Vein"] + pixCntsAuricle["Lateral"] + pixCntsAuricle["Primary Intermediate"] +pixCntsAuricle["Small"] +pixCntsAuricle["Transverse"] +pixCntsAuricle["Fusion"]
            totalVeinPixelsAuricle = pixCntsAuricle["Lateral"] + pixCntsAuricle["Primary Intermediate"] +pixCntsAuricle["Small"] +pixCntsAuricle["Transverse"] +pixCntsAuricle["Fusion"]

            totalLeafPixelsSheath = totalLeafPixelsSheath
            totalVeinPixelsSheath = totalVeinPixelsSheath

            #add the auricle numbers to sheath
            #totalLeafPixelsSheath = totalLeafPixelsSheath + totalLeafPixelsAuricle
            #totalVeinPixelsSheath = totalVeinPixelsSheath + totalVeinPixelsAuricle

            if totalLeafPixelsSheath == 0:
                generalVeinDensitySheath = 0
                lateralOverLeafSheath = 0
                intermediateOverLeafSheath = 0
                smallOverLeafSheath = 0
                fusionOverLeafSheath = 0
                transverseOverLeafSheath = 0

            else:
                generalVeinDensitySheath = totalVeinPixelsSheath/totalLeafPixelsSheath
                lateralOverLeafSheath = pixCntsSheath["Lateral"]/totalLeafPixelsSheath
                intermediateOverLeafSheath= pixCntsSheath["Primary Intermediate"]/totalLeafPixelsSheath
                smallOverLeafSheath = pixCntsSheath["Small"]/totalLeafPixelsSheath
                fusionOverLeafSheath = pixCntsSheath["Fusion"]/totalLeafPixelsSheath
                transverseOverLeafSheath = pixCntsSheath["Transverse"]/totalLeafPixelsSheath
                #if including auricle segments in sheath count:
                '''
                generalVeinDensitySheath = totalVeinPixelsSheath/totalLeafPixelsSheath
                lateralOverLeafSheath = (pixCntsSheath["Lateral"]+pixCntsAuricle["Lateral"])/totalLeafPixelsSheath
                intermediateOverLeafSheath= (pixCntsSheath["Primary Intermediate"]+pixCntsAuricle["Primary Intermediate"])/totalLeafPixelsSheath
                smallOverLeafSheath = (pixCntsSheath["Small"]+pixCntsAuricle["Small"])/totalLeafPixelsSheath
                fusionOverLeafSheath = (pixCntsSheath["Fusion"]+pixCntsAuricle["Fusion"])/totalLeafPixelsSheath
                transverseOverLeafSheath = (pixCntsSheath["Transverse"]+pixCntsAuricle["Transverse"])/totalLeafPixelsSheath
                '''

            '''
            print("LeafPix", totalLeafPixels)
            print("Vein/Leaf: ", generalVeinDensity)
            print("Lateral/Leaf: ", lateralOverLeaf)
            print("Intermediate/Leaf: ", lateralOverIntermediate)
            print("Small/Leaf: ", smallOverLeaf)
            print("Fusion/Leaf: ", fusionOverLeaf)
            print("Fusion/Small: ", fusionOverSmall)
            print("Transverse/Leaf: ", transverseOverLeaf)
            '''

            o.write(family  + ","+ leaf + "," + half +"," 
                    + wiDivName +"," + ear + "," + year +","
                    + str(generalVeinDensityImage) +"," + str(generalVeinDensityBlade) +","+str(generalVeinDensitySheath)+","
                    + str(lateralOverLeafImage) + "," + str(lateralOverLeafBlade) +"," +str(lateralOverLeafSheath)+"," 
                    + str(intermediateOverLeafImage) +"," + str(intermediateOverLeafBlade) + "," + str(intermediateOverLeafSheath) +","
                    + str(smallOverLeafImage) + "," + str(smallOverLeafBlade) + "," + str(smallOverLeafSheath)+"," 
                    + str(fusionOverLeafImage) + "," + str(fusionOverLeafBlade) + "," + str(fusionOverLeafSheath) + ","
                    + str(transverseOverLeafImage) + "," + str(transverseOverLeafBlade) + "," + str(transverseOverLeafSheath)
                    + "\n")
            o.close()


    allPhenos = open("phenotyping.csv", "w")
    allPhenos.write("Family, Leaf, Half, WiDivName, Ear, Year,"+
                    "VeinPix/LeafPix_Img, VeinPix/LeafPix_Blade, VeinPix/LeafPix_Sheath," +
                    "LateralPix/LeafPix_Img, LateralPix/LeafPix_Blade, LateralPix/LeafPix_Sheath,"+
                    "IntermediatePix/LeafPix_Img, IntermediatePix/LeafPix_Blade, IntermediatePix/LeafPix_Sheath,"+
                    "SmallPix/LeafPix_Img,  SmallPix/LeafPix_Blade,  SmallPix/LeafPix_Sheath,"+
                    "FusionPix/LeafPix_Img, FusionPix/LeafPix_Blade, FusionPix/LeafPix_Sheath,"+
                    "TransversePix/LeafPix_Img, TransversePix/LeafPix_Blade, TransversePix/LeafPix_Sheath \n")

    for mask in maskList:

        imgName = os.path.split(mask)[-1].split(".")[0]
        family,leaf,half = imgName.split("_")

        phenoFile = os.path.split(mask)[0]+"/"+imgName+"_phenotyping.csv"
        o = open(phenoFile, "r")
        fileLines = o.readlines()
        #print(fileLines[1])
        allPhenos.write(fileLines[1])
    
    allPhenos.close()


class MaskQuantifier():
    
    def __init__(self):
        self.device = findGPU()

    def countClassPixels(self, inMask, inCompMask):
        mask =  cv2.cvtColor(cv2.imread(inMask, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        compartmentMask = cv2.imread(inCompMask, cv2.IMREAD_GRAYSCALE )
    
        classIDs = {"Not Leaf": 0, "Not Vein": 1, "Lateral": 2, "Primary Intermediate": 3, "Small": 4, "Transverse": 5, "Fusion": 6}
        
        classPixelCntsImage = {}
        classPixelCntsBlade = {}
        classPixelCntsSheath = {}
        classPixelCntsAuricle = {}

        mask = torch.from_numpy(mask).to(self.device)
        compartmentMask = torch.from_numpy(compartmentMask).unsqueeze(2).to(self.device)
        comboMask = torch.cat((mask, compartmentMask), dim = 2)
        #print(comboMask)


        classColorsImage =  {"Not Leaf": [255,128,0], 
                       "Not Vein": [0,0,0], 
                       "Lateral": [255,0,255], 
                       "Primary Intermediate": [0, 255, 255], 
                       "Small": [0,255,0], 
                       "Transverse": [0,0,255], 
                       "Fusion": [255,255,0]}
        
        
        classColorsBlade = {"Not Leaf": [255,128,0,0], 
                       "Not Vein": [0,0,0,0], 
                       "Lateral": [255,0,255,0], 
                       "Primary Intermediate": [0, 255, 255,0], 
                       "Small": [0,255,0,0], 
                       "Transverse": [0,0,255,0], 
                       "Fusion": [255,255,0,0]}
        
        classColorsAuricle = {"Not Leaf": [255,128,0,100], 
                       "Not Vein": [0,0,0,100], 
                       "Lateral": [255,0,255,100], 
                       "Primary Intermediate": [0, 255, 255,100], 
                       "Small": [0,255,0,100], 
                       "Transverse": [0,0,255,100], 
                       "Fusion": [255,255,0,100]}
        
        classColorsSheath = {"Not Leaf": [255,128,0,200], 
                       "Not Vein": [0,0,0,200], 
                       "Lateral": [255,0,255,200], 
                       "Primary Intermediate": [0, 255, 255,200], 
                       "Small": [0,255,0,200], 
                       "Transverse": [0,0,255,200], 
                       "Fusion": [255,255,0,200]}
        
      
        for c in classColorsImage:
    
            imagePixCnt = torch.sum(torch.where((mask.eq(torch.Tensor(classColorsImage[c]).to(self.device))).all(axis=2), True, False)) 

            bladePixCnt = torch.sum(torch.where((comboMask.eq(torch.Tensor(classColorsBlade[c]).to(self.device))).all(axis=2), True, False))
            auriclePixCnt = torch.sum(torch.where((comboMask.eq(torch.Tensor(classColorsAuricle[c]).to(self.device))).all(axis=2), True, False)) 
            sheathPixCnt = torch.sum(torch.where((comboMask.eq(torch.Tensor(classColorsSheath[c]).to(self.device))).all(axis=2), True, False)) 
            
            #print(c, imagePixCnt, bladePixCnt, auriclePixCnt, sheathPixCnt)

            classPixelCntsImage[c] = imagePixCnt.cpu().item()
            classPixelCntsBlade[c] = bladePixCnt.cpu().item()
            classPixelCntsSheath[c] = sheathPixCnt.cpu().item()
            classPixelCntsAuricle[c] = auriclePixCnt.cpu().item()

        #print(classPixelCnts)
        #print(sum(classPixelCnts.values()))

        return classPixelCntsImage, classPixelCntsBlade, classPixelCntsSheath, classPixelCntsAuricle

    def quantify(self, inMask):
        mask =  cv2.cvtColor(cv2.imread(inMask, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    
        #BGR
        #Code here is to get connected components for each class, maybe use later.
        '''
        notLeaf = self.isolateClass("Not Leaf", [0,128,255], mask)
        notVein = self.isolateClass("Not Vein", [0,0,0], mask)
        lateral  = self.isolateClass("Lateral", [255,0,255], mask)
        primaryIntermediate = self.isolateClass("Primary Intermediate", [255, 255, 0], mask)
        smallIntermediate = self.isolateClass("Small", [0,255,0], mask)
        transverse = self.isolateClass("Transverse", [255,0,0], mask)
        fusion = self.isolateClass("Fusion", [0,255,255], mask)
        '''

        #connected components for transverse
        transverse = self.isolateClass("Transverse", [255,0,0], mask)        
        #cv2.imwrite('transverseCCs.png', transverse.colorMask)

       
        ''' some random stuff for color instances
        label_hue = np.uint8(179*labelsImg/np.max(labelsImg))
        blank_ch = 255*np.ones_like(label_hue)
        labelsImg = cv2.merge([label_hue, blank_ch, blank_ch])

        # cvt to BGR for display
        labelsImg = cv2.cvtColor(labelsImg, cv2.COLOR_HSV2BGR)

        # set bg label to black
        labelsImg[label_hue==0] = 0
        '''


        '''
        intermediateCount = primaryIntermediate.count + smallIntermediate.count
        display1 = np.concatenate((mask,lateral.colorMask, primaryIntermediate.colorMask), axis=1)
        display2 = np.concatenate((smallIntermediate.colorMask, transverse.colorMask, fusion.colorMask), axis=1)
        display1 = cv2.resize(display1, (900,300), interpolation = cv2.INTER_AREA)
        display2 = cv2.resize(display2, (900,300), interpolation = cv2.INTER_AREA)
        display = np.concatenate((display1, display2), axis=0)
        '''

        '''
        classPixelCnts = {}
        classColors = {"Not Leaf": [0,128,255], "Not Vein": [0,0,0], "Lateral": [255,0,255], "Primary Intermediate": [255, 255, 0], "Small": [0,255,0], "Transverse": [255,0,0], "Fusion": [0,255,255]}

        for c in classColors:
            pixCnt = np.sum(mask == classColors[c]) 
            classPixelCnts[c] = pixCnt

        print(classPixelCnts)
        '''

        return [transverse]


    def isolateClass(self, name, inColor, multiMask):
        classMask = np.zeros(multiMask.shape, dtype=np.uint8)
        classMask[np.where((multiMask == inColor).all(axis=2))] = [1,1,1]
        numberOfLabels, labelsImg, stats, centroid = cv2.connectedComponentsWithStats(cv2.cvtColor(classMask, cv2.COLOR_BGR2GRAY))
        colorClassMask = classMask.copy()
        colorClassMask[np.where((multiMask == inColor).all(axis=2))] = inColor
        veinType = VeinType(name, classMask, colorClassMask, numberOfLabels, labelsImg, stats, centroid)
        return veinType

class VeinType():
    def __init__(self, name, binaryMask, colorMask, labelCount, labelImage, stats, centroid):
        self.name = name
        self.binaryMask = binaryMask
        self.colorMask = colorMask
        self.count = labelCount - 1
        self.labelImage = labelImage
        self.stats = stats
        self.centroid = centroid


#Have Phenotype class, for more complex traits?


if __name__ == "__main__":
    main()

