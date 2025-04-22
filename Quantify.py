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
    #modelDir = "07.21.23_09.30PM_074"

    modelDir = "05.15.24_03.17PM_143"

    maskDirectory = "D:/Box/LeafImages/OutputMasks"

    maskList = []
    
    #deprecated...needs actual files now
    #pixCountsTest = maskQuantifier.countClassPixels("classCols.png","compartmentCols.png")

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
            o.write("Family,Leaf,Half,WiDivName,Ear,Year,"+
                    "VeinPixDensity_Blade,VeinPixDensity_Sheath," +
                    "LateralPixDensity_Blade,LateralPixDensity_Sheath,"+
                    "IntermediatePixDensity_Blade,IntermediatePixDensity_Sheath,"+
                    "SmallPixDensity_Blade,SmallPixDensity_Sheath,"+
                    "FusionPixDensity_Blade,FusionPixDensity_Sheath,"+
                    "TransversePixDensity_Blade,TransversePixDensity_Sheath,"+
                    "SmallInterPixDensity_Blade, SmallInterPixDensity_Sheath,"+
                    "LongVeinPixDensity_Blade,LongVeinPixDensity_Sheath,"+
                    "FusionPixDensity_NotVein_Blade," +
                    "Transverse_cm2_Blade,Transverse_cm2_Sheath,"+
                    "LongVeins_cm_Blade,LongVeins_cm_Sheath," +
                    "IVD_mm_CenterCenter_Blade,IVD_mm_CenterCenter_Sheath," +
                    "IVD_mm_CenterCenter_StdDev_Blade,IVD_mm_CenterCenter_StdDev_Sheath," + 
                    "IVD_mm_EdgeEdge_Blade,IVD_mm_EdgeEdge_Sheath," +
                    "IVD_mm_EdgeEdge_StdDev_Blade,IVD_mm_EdgeEdge_StdDev_Sheath," +
                    "VeinWidth_mm_Blade,VeinWidth_mm_Sheath," +
                    "Lateral_IVD_mm_EdgeEdge_Blade,Lateral_IVD_mm_EdgeEdge_Sheath," +
                    "InterPerLateralPair_Blade," +
                    "SmallInterPerLateralPair_Blade,SmallInterPerLateralPair_Sheath," +
                    "SmallInter_IVD_mm_CenterCenter_Blade,"+
                    "LateralWidth_mm_Blade,LateralWidth_mm_Sheath,SmallInterWidth_mm_Blade,SmallInterWidth_mm_Sheath"+ "\n")
   
            print("Now processing:", imgName) 

            veinMask =  cv2.cvtColor(cv2.imread(mask, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            compartmentMask = cv2.imread(compartmentMask, cv2.IMREAD_GRAYSCALE )

            pixCnts= maskQuantifier.countClassPixels(veinMask,compartmentMask)
            pixCntsImage = pixCnts[0]
            pixCntsBlade = pixCnts[1]
            pixCntsSheath = pixCnts[2]
            pixCntsAuricle = pixCnts[3]
     
            '''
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
            '''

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

                smallInterOverLeafBlade = 0
                longOverLeafBlade = 0 
                fusionOverNotVeinBlade = 0

            else:
                generalVeinDensityBlade = totalVeinPixelsBlade/totalLeafPixelsBlade
                lateralOverLeafBlade = pixCntsBlade["Lateral"]/totalLeafPixelsBlade
                intermediateOverLeafBlade = pixCntsBlade["Primary Intermediate"]/totalLeafPixelsBlade
                smallOverLeafBlade = pixCntsBlade["Small"]/totalLeafPixelsBlade
                fusionOverLeafBlade = pixCntsBlade["Fusion"]/totalLeafPixelsBlade
                transverseOverLeafBlade = pixCntsBlade["Transverse"]/totalLeafPixelsBlade

                smallInterOverLeafBlade = (pixCntsBlade["Small"]+pixCntsBlade["Primary Intermediate"])/totalLeafPixelsBlade
                longOverLeafBlade = (pixCntsBlade["Small"]+pixCntsBlade["Primary Intermediate"]+pixCntsBlade["Lateral"])/totalLeafPixelsBlade
                fusionOverNotVeinBlade = (pixCntsBlade["Fusion"]/pixCntsBlade["Not Vein"])

            #calculating pixel counts for leaf compartment
            totalLeafPixelsSheath = pixCntsSheath["Not Vein"] + pixCntsSheath["Lateral"] + pixCntsSheath["Primary Intermediate"] +pixCntsSheath["Small"] +pixCntsSheath["Transverse"] +pixCntsSheath["Fusion"]
            totalVeinPixelsSheath = pixCntsSheath["Lateral"] + pixCntsSheath["Primary Intermediate"] + pixCntsSheath["Small"] + pixCntsSheath["Transverse"] + pixCntsSheath["Fusion"]

            totalLeafPixelsAuricle = pixCntsAuricle["Not Vein"] + pixCntsAuricle["Lateral"] + pixCntsAuricle["Primary Intermediate"] +pixCntsAuricle["Small"] +pixCntsAuricle["Transverse"] +pixCntsAuricle["Fusion"]
            totalVeinPixelsAuricle = pixCntsAuricle["Lateral"] + pixCntsAuricle["Primary Intermediate"] +pixCntsAuricle["Small"] +pixCntsAuricle["Transverse"] +pixCntsAuricle["Fusion"]

            totalLeafPixelsSheath = totalLeafPixelsSheath
            totalVeinPixelsSheath = totalVeinPixelsSheath

            if totalLeafPixelsSheath == 0:
                generalVeinDensitySheath = 0
                lateralOverLeafSheath = 0
                intermediateOverLeafSheath = 0
                smallOverLeafSheath = 0
                fusionOverLeafSheath = 0
                transverseOverLeafSheath = 0

                smallInterOverLeafSheath = 0
                longOverLeafSheath = 0
       

            else:
                generalVeinDensitySheath = totalVeinPixelsSheath/totalLeafPixelsSheath
                lateralOverLeafSheath = pixCntsSheath["Lateral"]/totalLeafPixelsSheath
                intermediateOverLeafSheath= pixCntsSheath["Primary Intermediate"]/totalLeafPixelsSheath
                smallOverLeafSheath = pixCntsSheath["Small"]/totalLeafPixelsSheath
                fusionOverLeafSheath = pixCntsSheath["Fusion"]/totalLeafPixelsSheath
                transverseOverLeafSheath = pixCntsSheath["Transverse"]/totalLeafPixelsSheath

                smallInterOverLeafSheath = (pixCntsSheath["Small"]+pixCntsSheath["Primary Intermediate"])/totalLeafPixelsSheath
                longOverLeafSheath = (pixCntsSheath["Small"]+pixCntsSheath["Primary Intermediate"]+pixCntsSheath["Lateral"])/totalLeafPixelsSheath

            transversePerCm2Blade, transversePerCm2Sheath = maskQuantifier.componentCount(veinMask, compartmentMask, className = "Transverse")

            #Slice-Based Phenotypes
            longVeins = np.zeros(veinMask.shape, dtype=np.uint8)
            longVeins[np.where((veinMask == [255,0,255]).all(axis=2))] = [255]  #extract laterals
            longVeins[np.where((veinMask == [0,255,255]).all(axis=2))] = [255] #extract intermediates
            longVeins[np.where((veinMask == [0,255,0]).all(axis=2))] = [255] #extract smalls
            longVeins = cv2.cvtColor(longVeins, cv2.COLOR_RGB2GRAY)

            longVeinsColor = np.zeros(veinMask.shape, dtype=np.uint8)
            longVeinsColor[np.where((veinMask == [255,0,255]).all(axis=2))] = [255,0,255]  #extract laterals
            longVeinsColor[np.where((veinMask == [0,255,255]).all(axis=2))] = [0,255,255] #extract intermediates
            longVeinsColor[np.where((veinMask == [0,255,0]).all(axis=2))] = [0,255,0] #extract smalls

            #cv2.imwrite("extraction.png", longVeins)
            #cv2.imwrite("extraction_color.png", cv2.cvtColor(longVeinsColor, cv2.COLOR_RGB2BGR))

            bladeMask = np.zeros(compartmentMask.shape, dtype=np.uint8) 
            sheathMask = np.zeros(compartmentMask.shape, dtype=np.uint8) 
            bladeMask[np.where(compartmentMask == [0])] = [255]
            sheathMask[np.where(compartmentMask == [200])] = [255]

            numberOfLabelsB, labelsImgB, statsB, centroidB = cv2.connectedComponentsWithStats(bladeMask)
            #maskQuantifier.visualizeComponents("blade_CC.png", bladeMask, statsB)
            bladeMask, bladeMaskArea = maskQuantifier.extractBiggestComponent(statsB, labelsImgB)

            numberOfLabelsS, labelsImgS, statsS, centroidS = cv2.connectedComponentsWithStats(sheathMask)
            #maskQuantifier.visualizeComponents("sheath_CC.png", sheathMask, statsS)
            sheathMask, sheathMaskArea = maskQuantifier.extractBiggestComponent(statsS, labelsImgS)

            #cv2.imwrite('bladeMask.png', bladeMask)
            #cv2.imwrite('sheathMask.png', sheathMask)

            bladeContour = cv2.findContours(bladeMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            bladeContour = bladeContour[0] if len(bladeContour) == 2 else bladeContour[1]

            sheathContour = cv2.findContours(sheathMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            sheathContour = sheathContour[0] if len(sheathContour) == 2 else sheathContour[1]

            bladeContourImg = np.zeros(bladeMask.shape, dtype=np.uint8)
            sheathContourImg = np.zeros(sheathMask.shape, dtype=np.uint8)

            cv2.drawContours(bladeContourImg, bladeContour, -1, (255), 60) 
            cv2.drawContours(sheathContourImg, sheathContour, -1, (255), 60) 

            #cv2.imwrite('bladeContour.png', bladeContourImg)
            #cv2.imwrite('sheathContour.png', sheathContourImg)

            minRectBlade = cv2.minAreaRect(bladeContour[0])
            box = np.int0(cv2.boxPoints(minRectBlade))
            cv2.drawContours(bladeContourImg,[box],0,255,40)
            #cv2.imwrite('bladeContourR.png', bladeContourImg)


            sheathPresent = True
            if(not sheathContour):
                sheathPresent = False

            print(sheathPresent)

            if(sheathPresent):
                minRectSheath = cv2.minAreaRect(sheathContour[0])
                box = np.int0(cv2.boxPoints(minRectSheath))
                cv2.drawContours(sheathContourImg,[box],0,255,40)
                #cv2.imwrite('sheathContourR.png', sheathContourImg)
                


                #longVeinsBlade = cv2.bitwise_and(longVeins,longVeins, mask = bladeMask)
                #longVeinsSheath = cv2.bitwise_and(longVeins,longVeins, mask = sheathMask)
                #cv2.imwrite('longVeinsBlade.png', longVeinsBlade)
                #cv2.imwrite('longVeinsSheath.png', longVeinsSheath)

                allVeinsBlade = cv2.bitwise_and(veinMask, veinMask, mask = bladeMask)
                allVeinsSheath = cv2.bitwise_and(veinMask, veinMask, mask = sheathMask)

                #cv2.imwrite('allVeinsBlade.png', cv2.cvtColor(allVeinsBlade,cv2.COLOR_RGB2BGR ))
                #cv2.imwrite('allVeinsSheath.png', cv2.cvtColor(allVeinsSheath,cv2.COLOR_RGB2BGR ))

                centerB, sizeB, angleB = minRectBlade 
                centerS, sizeS, angleS = minRectSheath

                rotatedLongVeinsBlade, longVeinsBladeCenter = maskQuantifier.rotateImage(longVeins, centerB, sizeB, angleB, compartment="blade")
                rotatedLongVeinsSheath, longVeinsSheathCenter = maskQuantifier.rotateImage(longVeins, centerS, sizeS, angleS, compartment="sheath")
    
                rotatedLongVeinsColorBlade, longVeinsBladeColorCenter = maskQuantifier.rotateImage(longVeinsColor, centerB, sizeB, angleB, compartment="blade")
                rotatedLongVeinsColorSheath, longVeinsSheathColorCenter = maskQuantifier.rotateImage(longVeinsColor, centerS, sizeS, angleS, compartment="sheath")

            os.makedirs("slices/", exist_ok=True)
            os.makedirs("slices/thick/color", exist_ok=True)
            os.makedirs("slices/thick/binary", exist_ok=True)
  
            if(bladeMaskArea>4000000 and sheathPresent):
                #print("Blade: ")                   
                #measurments on single pixel, all-subtype slices:
                bladeSlicesSinglePix = maskQuantifier.getSlices("blade", rotatedLongVeinsBlade, sizeB, longVeinsBladeCenter, 1)
                bladeSliceMeasurements = maskQuantifier.measureSlices(bladeSlicesSinglePix)
                averageVeinsPerCm_Blade, averageCenterCenterDist_Blade, averageCenterCenterDist_StdDev_Blade, averageEdgeEdgeDist_Blade, averageEdgeEdgeDist_StdDev_Blade, averageVeinWidth_Blade, validSliceList = bladeSliceMeasurements

                if(not averageVeinsPerCm_Blade==''):

                    #print("Getting Thick Blade slices for subtype processing...")
                    bladeSlicesCol = maskQuantifier.getSlices("blade", rotatedLongVeinsColorBlade, sizeB, longVeinsBladeColorCenter,  40, filename="slices/thick/color/")
                    bladeSlicesBin = maskQuantifier.getSlices("blade", rotatedLongVeinsBlade, sizeB, longVeinsBladeCenter, 40, filename="slices/thick/binary/")
                
                    #print("Processing Subtype Components - Blade")
                    bladeSubtypeComponents = maskQuantifier.processSubtypeSlices(bladeSlicesCol, bladeSlicesBin)
    
                    #print("\nSubtype Measures - Blade")
                    bladeSubtypeMeasurements = maskQuantifier.measureSubtypes(bladeSubtypeComponents, validSliceList)
                    averagelatLatSpace_Blade, averageInterCountBetweenLats_Blade, averageSmallInterCountBetweenLats_Blade,  averageSmallInterCenterCenterDist_Blade, averageLateralWidth_Blade, averageSmallInterWidth_Blade = bladeSubtypeMeasurements 
                else:
                    averagelatLatSpace_Blade, averageInterCountBetweenLats_Blade, averageSmallInterCountBetweenLats_Blade,  averageSmallInterCenterCenterDist_Blade, averageLateralWidth_Blade, averageSmallInterWidth_Blade = [""]*6 

            else:
                print("blade too small")
                averageVeinsPerCm_Blade, averageCenterCenterDist_Blade, averageCenterCenterDist_StdDev_Blade, averageEdgeEdgeDist_Blade, averageEdgeEdgeDist_StdDev_Blade,  averageVeinWidth_Blade, validSliceList = [""]*7
                averagelatLatSpace_Blade, averageInterCountBetweenLats_Blade, averageSmallInterCountBetweenLats_Blade, averageSmallInterCenterCenterDist_Blade, averageLateralWidth_Blade, averageSmallInterWidth_Blade  = [""]*6

            if(sheathMaskArea>2000000 and sheathPresent):
                #print("Sheath:")
                #measurments on single pixel, all-subtype slices:
                sheathSlicesSinglePix = maskQuantifier.getSlices("sheath", rotatedLongVeinsSheath, sizeS, longVeinsSheathCenter, 1)
                sheathSliceMeasurements = maskQuantifier.measureSlices(sheathSlicesSinglePix)
                averageVeinsPerCm_Sheath, averageCenterCenterDist_Sheath, averageCenterCenterDist_StdDev_Sheath, averageEdgeEdgeDist_Sheath, averageEdgeEdgeDist_StdDev_Sheath, averageVeinWidth_Sheath, validSliceList = sheathSliceMeasurements
            
                if(not averageVeinsPerCm_Sheath==''):
                    #print("Getting Thick Sheath slices for subtype processing...")
                    sheathSlicesCol = maskQuantifier.getSlices("sheath", rotatedLongVeinsColorSheath, sizeS, longVeinsSheathColorCenter,  40, filename="slices/thick/color/")
                    sheathSlicesBin = maskQuantifier.getSlices("sheath", rotatedLongVeinsSheath, sizeS, longVeinsSheathCenter, 40, filename="slices/thick/binary/")
                    
                    #print("Processing Subtype Components - Sheath")
                    sheathSubtypeComponents = maskQuantifier.processSubtypeSlices(sheathSlicesCol, sheathSlicesBin)
                
                    #print("\nSubtype Measures - Sheath")
                    sheathSubtypeMeasurements = maskQuantifier.measureSubtypes(sheathSubtypeComponents, validSliceList)
                    averagelatLatSpace_Sheath, averageInterCountBetweenLats_Sheath, averageSmallInterCountBetweenLats_Sheath,  averageSmallInterCenterCenterDist_Sheath, averageLateralWidth_Sheath, averageSmallInterWidth_Sheath = sheathSubtypeMeasurements 
                else:
                    averagelatLatSpace_Sheath, averageInterCountBetweenLats_Sheath, averageSmallInterCountBetweenLats_Sheath,  averageSmallInterCenterCenterDist_Sheath, averageLateralWidth_Sheath, averageSmallInterWidth_Sheath  = [""]*6
            else:
                print("sheath too small")
                averageVeinsPerCm_Sheath, averageCenterCenterDist_Sheath, averageCenterCenterDist_StdDev_Sheath, averageEdgeEdgeDist_Sheath, averageEdgeEdgeDist_StdDev_Sheath, averageVeinWidth_Sheath, validSliceList = [""]*7
                averagelatLatSpace_Sheath, averageInterCountBetweenLats_Sheath, averageSmallInterCountBetweenLats_Sheath,  averageSmallInterCenterCenterDist_Sheath, averageLateralWidth_Sheath, averageSmallInterWidth_Sheath = [""]*6

            o.write(family  + ","+ leaf + "," + half +"," 
                    + wiDivName +"," + ear + "," + year +","
                    + str(generalVeinDensityBlade) +","+str(generalVeinDensitySheath)+","
                    + str(lateralOverLeafBlade) +"," +str(lateralOverLeafSheath)+"," 
                    + str(intermediateOverLeafBlade) + "," + str(intermediateOverLeafSheath) +","
                    + str(smallOverLeafBlade) + "," + str(smallOverLeafSheath)+"," 
                    + str(fusionOverLeafBlade) + "," + str(fusionOverLeafSheath) + ","
                    + str(transverseOverLeafBlade) + "," + str(transverseOverLeafSheath) + ","
                    + str(smallInterOverLeafBlade) + "," + str(smallInterOverLeafSheath) + ","
                    + str(longOverLeafBlade) + "," + str(longOverLeafSheath) + ","
                    + str(fusionOverNotVeinBlade) + ","
                    + str(transversePerCm2Blade) + "," + str(transversePerCm2Sheath) +","
                    + str(averageVeinsPerCm_Blade) + "," + str(averageVeinsPerCm_Sheath) + ","
                    + str(averageCenterCenterDist_Blade) + "," + str(averageCenterCenterDist_Sheath) + ","
                    + str(averageCenterCenterDist_StdDev_Blade) + "," + str(averageCenterCenterDist_StdDev_Sheath) + ","
                    + str(averageEdgeEdgeDist_Blade) + "," + str(averageEdgeEdgeDist_Sheath) + ","
                    + str(averageEdgeEdgeDist_StdDev_Blade) + "," + str(averageEdgeEdgeDist_StdDev_Sheath) + ","
                    + str(averageVeinWidth_Blade) +"," + str(averageVeinWidth_Sheath) +","
                    + str(averagelatLatSpace_Blade) + "," + str(averagelatLatSpace_Sheath) + ","
                    + str(averageInterCountBetweenLats_Blade) + ","
                    + str(averageSmallInterCountBetweenLats_Blade) + "," + str(averageSmallInterCountBetweenLats_Sheath) + "," 
                    + str(averageSmallInterCenterCenterDist_Blade) + ","
                    + str(averageLateralWidth_Blade) + "," + str(averageLateralWidth_Sheath) + ","
                    + str(averageSmallInterWidth_Blade) + "," + str(averageSmallInterWidth_Sheath) + ","
                    + "\n")
            o.close()

    allPhenos = open("phenotyping.csv", "w")
    allPhenos.write("Family,Leaf,Half,WiDivName,Ear,Year,"+
                    "VeinPixDensity_Blade,VeinPixDensity_Sheath," +
                    "LateralPixDensity_Blade,LateralPixDensity_Sheath,"+
                    "IntermediatePixDensity_Blade,IntermediatePixDensity_Sheath,"+
                    "SmallPixDensity_Blade,SmallPixDensity_Sheath,"+
                    "FusionPixDensity_Blade,FusionPixDensity_Sheath,"+
                    "TransversePixDensity_Blade,TransversePixDensity_Sheath,"+
                    "SmallInterPixDensity_Blade, SmallInterPixDensity_Sheath,"+
                    "LongVeinPixDensity_Blade,LongVeinPixDensity_Sheath,"+
                    "FusionPixDensity_NotVein_Blade," +
                    "Transverse_cm2_Blade,Transverse_cm2_Sheath,"+
                    "LongVeins_cm_Blade,LongVeins_cm_Sheath," +
                    "IVD_mm_CenterCenter_Blade,IVD_mm_CenterCenter_Sheath," +
                    "IVD_mm_CenterCenter_StdDev_Blade,IVD_mm_CenterCenter_StdDev_Sheath," + 
                    "IVD_mm_EdgeEdge_Blade,IVD_mm_EdgeEdge_Sheath," +
                    "IVD_mm_EdgeEdge_StdDev_Blade,IVD_mm_EdgeEdge_StdDev_Sheath," +
                    "VeinWidth_Blade,VeinWidth_Sheath," +
                    "Lateral_IVD_mm_EdgeEdge_Blade,Lateral_IVD_mm_EdgeEdge_Sheath," +
                    "InterPerLateralPair_Blade," +
                    "SmallInterPerLateralPair_Blade,SmallInterPerLateralPair_Sheath," +
                    "SmallInter_IVD_mm_CenterCenter_Blade,"+
                    "LateralWidth_Blade,LateralWidth_Sheath,SmallInterWidth_Blade,SmallInterWidth_Sheath"+ "\n")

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
        mask = inMask
        compartmentMask = inCompMask
    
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

    def componentCount(self, vMask, cMask, className = "Transverse"):
        veinMask =  vMask
        compartmentMask = cMask
    
        bladeMask = np.zeros(compartmentMask.shape, dtype=np.uint8) 
        sheathMask = np.zeros(compartmentMask.shape, dtype=np.uint8) 

        bladeMask[np.where(compartmentMask == [0])] = [255]
        sheathMask[np.where(compartmentMask == [200])] = [255]

        #cv2.imwrite('bladeMask.png', bladeMask)
        #cv2.imwrite('sheathMask.png', sheathMask)

        veinMaskBlade = cv2.bitwise_and(veinMask, veinMask, mask =  bladeMask)
        veinMaskSheath = cv2.bitwise_and(veinMask,veinMask, mask = sheathMask)

        #connected components
        componentsBlade = self.isolateClass(className, [0,0,255], veinMaskBlade)    
        #print(componentsBlade.count)    

        componentsSheath = self.isolateClass(className, [0,0,255], veinMaskSheath)    
        #print(componentsSheath.count)


        #6400 dpi scan at 0.75 scale -> 4800 dpi = 1889.76 dpcm
        #1889.76 ^ 2 = 3571192.8576 dots per sq cm
        #blade pixels / 3571192.8576 = sq cm of blade
        bladePix = np.sum(bladeMask == 255)
        sheathPix = np.sum(sheathMask == 255)
        #print(bladePix, sheathPix)

        perCm2_Blade = componentsBlade.count / (bladePix/3571192.8576)
        perCm2_Sheath = componentsSheath.count / (sheathPix/3571192.8576)

        #print("per cm2 blade: ", perCm2_Blade,"per cm2 sheath:" ,perCm2_Sheath)

        #cv2.imwrite('className'+'_Blade.png', cv2.cvtColor(componentsBlade.colorMask, cv2.COLOR_RGB2BGR))
        #cv2.imwrite('className'+'_Sheath.png', cv2.cvtColor(componentsSheath.colorMask, cv2.COLOR_RGB2BGR))
      
        return [perCm2_Blade,perCm2_Sheath]


    def isolateClass(self, name, inColor, multiMask):
        classMask = np.zeros(multiMask.shape, dtype=np.uint8)
        classMask[np.where((multiMask == inColor).all(axis=2))] = [1,1,1]
        numberOfLabels, labelsImg, stats, centroid = cv2.connectedComponentsWithStats(cv2.cvtColor(classMask, cv2.COLOR_BGR2GRAY))
        
        #adjust number of counted labels based on minimum area

        stats = stats[1:] #dropping background component
        minimumArea = 5  #5 pixels as minimum area for connected component
        componentsFiltered = []
        for i, s in enumerate(stats):
            x1,y1,w,h,area = s
            if(area>minimumArea):
                componentsFiltered.append(s)

        numberOfLabelsFilt = len(componentsFiltered)

        colorClassMask = classMask.copy()
        colorClassMask[np.where((multiMask == inColor).all(axis=2))] = inColor
        veinType = VeinType(name, classMask, colorClassMask, numberOfLabelsFilt, labelsImg, stats, centroid)
        return veinType
    
    def visualizeComponents(self, filename, ccimg, stats):
        ccimg = cv2.cvtColor(ccimg, cv2.COLOR_GRAY2RGB)
        stats = stats[1:] #dropping background component
        for s in (stats):
            x1,y1,w,h,area = s
            # Coordinate of the bounding box 
            pt1 = (x1, y1) 
            pt2 = (x1+ w, y1+h) 
            # Bounding boxes for each component 
            ccimg = cv2.rectangle(ccimg,pt1,pt2, (0, 255, 0), 20) 
        cv2.imwrite(filename, ccimg)

    def extractBiggestComponent(self, stats, labels):
        stats = stats[1:] #dropping background component
        areaMax = 0
        areaMaxID = 0
        for i, s in enumerate(stats):
            x1,y1,w,h,area = s
            if(area>areaMax):
                areaMax = area
                areaMaxID = i
        areaMaxID += 1 #w/o this ID won't match label because of bg being 0 in labels matrix
        #print(areaMax, areaMaxID)
        biggestComponent = np.zeros(labels.shape, dtype=np.uint8)
        biggestComponent[np.where(labels == areaMaxID)] = [255]
        return biggestComponent, areaMax
    

    def rotateImage(self, image, center, size, angle, compartment="c"):
        #print(compartment, " compartment angle: ", angle)

        #print(size[0],size[1])

        #angle to rotate depends on size orientation, which way is 'up'
        if(size[0]>size[1]):
            #print("angle = angle")
            angle = angle
        else:
            #print("angle = -(90-angle)")
            angle = -(90-angle)
        
        imageSize = image.shape[:2]
        #print(imageSize)
        #padding to prevent image clipping when rotating
        if( imageSize[0]<27767 and  imageSize[1]<27767):    #warpAffine max size is 32767 total
            paddingVal = 2500

        elif ( imageSize[0]<30767 and  imageSize[1]<30767):
            paddingVal = 1000

        else:
            paddingVal = 500

        centerPad = (center[0]+paddingVal, center[1]+paddingVal)
        image = cv2.copyMakeBorder(image, paddingVal, paddingVal, paddingVal, paddingVal, cv2.BORDER_CONSTANT, None, 0)
        
        rotMat = cv2.getRotationMatrix2D(centerPad, angle, 1.0)
        height, width = image.shape[:2] 
        #print(height, width)
        rotated = cv2.warpAffine(image, rotMat, (width, height))

        
        '''
        if(rotated.ndim > 2):
            cv2.imwrite(compartment+'_rotated_color.png', cv2.cvtColor(rotated, cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(compartment+'_rotated.png', rotated)
        '''
            
        '''
        if(rotated.ndim > 2):
            coordRot = cv2.cvtColor(rotated, cv2.COLOR_RGB2GRAY)
        else:
            coordRot = rotated

        coords = cv2.findNonZero(coordRot) # Find all non-zero points (text)
        x, y, w, h = cv2.boundingRect(coords) # Find minimum spanning bounding box
        rect = rotated[y:y+h, x:x+w]

        if(rotated.ndim > 2):
            cv2.imwrite(compartment+'_rect_color.png', cv2.cvtColor(rect, cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(compartment+'_rect.png', rect)
        '''

        return rotated, centerPad



    def getSlices(self, compartment, image, size, center, sliceWidth, filename="./slices/"):
        
        if(compartment=="blade"):
            slices = 31
            sliceSpacing = 100
        elif(compartment=="sheath"):
            slices = 15
            sliceSpacing = 100

        sampleRange = slices*sliceSpacing
        sliceList = []

        if(sliceWidth==1):
            for s in range(slices):
                slice = image[int(center[1]-(min(size)/2))-25:int(center[1]+(min(size)/2))+25, (int(center[0]-(sampleRange/2)))+(s*sliceSpacing)]
                ret, slice = cv2.threshold(slice, 240, 255, cv2.THRESH_BINARY)

                sliceList.append(slice)
                #wide slices just for imaging:
                sliceWide = cv2.resize(slice, (slice.shape[1]*500, slice.shape[0]), interpolation = cv2.INTER_NEAREST)
                #cv2.imwrite(filename+compartment+"_slice_"+str(s).zfill(3) + ".png", sliceWide)
        else:
            if(compartment=="sheath"):
                thickSampHeight = min(size)/2
            elif(compartment=="blade"):
                thickSampHeight = 1000
            for s in range(slices):
                #thick slices don't span entire leaf
                slice = image[int(center[1]-thickSampHeight):int(center[1]+thickSampHeight), int((int(center[0]-(sampleRange/2))-(sliceWidth/2))+(s*sliceSpacing)):int((int(center[0]-(sampleRange/2))+(sliceWidth/2))+(s*sliceSpacing))]
                ret, slice = cv2.threshold(slice, 240, 255, cv2.THRESH_BINARY)

                sliceList.append(slice)
                #cv2.imwrite(filename+compartment+"_slice_"+str(s).zfill(3) + ".png", cv2.cvtColor(slice, cv2.COLOR_RGB2BGR))

        return sliceList
    

    def measureSlices(self, sliceList):

        veinsPerCm_SliceCounts = []
        centerCenterDist_SliceAverages = []
        edgeEdgeDist_SliceAverages = []
        veinWidth_SliceAverages = []


        centerCenterDist_SliceStdDevs = []
        edgeEdgeDist_SliceStdDevs = []

        '''
        pixel to cm conversion:
        6400 dpi scan at 0.75 scale -> 4800 dpi = 1889.76 dpcm
        leaf pixels / 1889.76 = cm of leaf
        leaf pixels / 188.9764 = mm of leaf
        '''
        validSlices = [True]*len(sliceList)

        for s,slice in enumerate(sliceList):
            numberOfLabels, labels, stats, centroids = cv2.connectedComponentsWithStats(slice)
            
            invalidSlice = False
       
            labelCount = numberOfLabels-1
            if(labelCount<6):
                invalidSlice = True
                validSlices[s] = False
                continue

            firstVeinTop = stats[1,cv2.CC_STAT_TOP]
            lastVeinBot = stats[-1,cv2.CC_STAT_TOP] + stats[-1,cv2.CC_STAT_HEIGHT]

            measuredPixels = lastVeinBot - firstVeinTop
            
            measuredCm = measuredPixels/1889.76 

            #print("measuredCm:", measuredCm, "    labelCount:", labelCount)

            veinsPerCm = labelCount / measuredCm
            #print("veinsPerCm", veinsPerCm)

            veinWidths = []

            #calculating interveinal distance -- edge-to-edge
            edgeEdgeDists = []
            for i in range(len(stats)):
                if(i>0):
                    if(i<len(stats)-1):
                        currentBottomEdge = stats[i,cv2.CC_STAT_TOP] + stats[i,cv2.CC_STAT_HEIGHT]
                        neighborTopEdge = stats[i+1,cv2.CC_STAT_TOP] 
                        #print("currentBottomEdge:", currentBottomEdge, "  neighborTopEdge:", neighborTopEdge)
                        edgeEdgeDist = (neighborTopEdge - currentBottomEdge)/188.9764   #convert pix to mm
                        if(edgeEdgeDist>1.0): #slice with big gaps is thrown out
                            invalidSlice = True
                            validSlices[s] = False
                        edgeEdgeDists.append(edgeEdgeDist)

                    width = stats[i, cv2.CC_STAT_AREA]/188.9764 
                    if(width>2.65):
                        invalidSlice = True
                        validSlices[s] = False
                    else:
                        veinWidths.append(width)

            if(len(edgeEdgeDists)!=0 and not invalidSlice):
                edgeEdgeDistAvg = np.mean(edgeEdgeDists)
                edgeEdgeDist_SliceAverages.append(edgeEdgeDistAvg)

                edgeEdgeDistStdDev = np.std(edgeEdgeDists, ddof=1) #using Bessel's corrected sample standard deviation
                edgeEdgeDist_SliceStdDevs.append(edgeEdgeDistStdDev)

            if(len(veinWidths)!=0 and not invalidSlice):
                veinWidthAvg = np.mean(veinWidths)
                veinWidth_SliceAverages.append(veinWidthAvg)

            #calculating interveinal distance -- center-to-center
            centerCenterDists = []
            for i in range(len(centroids)):
                if(i>0): #skipping background component
                    if(i<len(centroids)-1):
                        currentPosition = centroids[i][1]
                        neighborPosition = centroids[i+1][1]
                        #print(currentPosition, neighborPosition)
                        centerCenterDist = (neighborPosition - currentPosition)/188.9764 #convert pix to mm
                        centerCenterDists.append(centerCenterDist)

            if(len(centerCenterDists)!=0 and not invalidSlice):
                centerCenterDistAvg = np.mean(centerCenterDists)
                centerCenterDist_SliceAverages.append(centerCenterDistAvg)
                
                centerCenterDistStdDev = np.std(centerCenterDists, ddof=1) #using Bessel's corrected sample standard deviation
                centerCenterDist_SliceStdDevs.append(centerCenterDistStdDev)

            if(not invalidSlice):
                veinsPerCm_SliceCounts.append(veinsPerCm) #dropping background component when counting



        print("Valid Slices:", validSlices)
        validSliceThreshold = int(len(sliceList)/2)

        if(sum(validSlices)>validSliceThreshold):
            averageVeinsPerCm = np.mean(veinsPerCm_SliceCounts)

            averageCenterCenterDist = np.mean(centerCenterDist_SliceAverages)
            averageEdgeEdgeDist = np.mean(edgeEdgeDist_SliceAverages)
    
            averageCenterCenterDist_StdDev = np.mean(centerCenterDist_SliceStdDevs)
            averageEdgeEdgeDist_StdDev = np.mean(edgeEdgeDist_SliceStdDevs)

            averageVeinWidth = np.mean(veinWidth_SliceAverages)

        else: averageVeinsPerCm, averageCenterCenterDist, averageCenterCenterDist_StdDev, averageEdgeEdgeDist, averageEdgeEdgeDist_StdDev, averageVeinWidth = ['']*6
    
        '''
        print("Average Veins Per Cm: ", averageVeinsPerCm)
        print("Average Center-Center Dist: ", averageCenterCenterDist)
        print("Average Center-Center Std Dev: ",  averageCenterCenterDist_StdDev)
        print("Average Edge-Edge Dist: ", averageEdgeEdgeDist)
        print("Average Edge-Edge Std Dev: ", averageEdgeEdgeDist_StdDev)
        print("\n")
        '''

        return [averageVeinsPerCm, averageCenterCenterDist, averageCenterCenterDist_StdDev, averageEdgeEdgeDist, averageEdgeEdgeDist_StdDev, averageVeinWidth, validSlices]

    def processSubtypeSlices(self, colorSlices, binarySlices):
        subtypes = ["lateral","intermediate","small"]
        subtypeValues = [(255,0,255),(0,255,255),(0,255,0)]
        typedComponents = []

        for i,slice in enumerate(binarySlices):
            typedComponentsSlice = []

            numberOfLabels, labels, stats, centroids = cv2.connectedComponentsWithStats(slice)
    
            correctedColorSlice = np.zeros(colorSlices[i].shape,dtype=np.uint8)
            
            #print("Processing CCs on thick slice", i) #this step takes a bit of time
            for l in range(1,numberOfLabels):
                if(stats[l,cv2.CC_STAT_AREA ]>60):
                    labelIsolation = np.zeros( labels.shape, dtype=np.uint8)
                    labelIsolation[np.where(labels == [l])] = [255]
                    maskedSliceLabel = cv2.bitwise_and(colorSlices[i],colorSlices[i], mask = labelIsolation)

                    #probably this is what is taking a bit of time...
                    latPixTally = (maskedSliceLabel == (255,0,255)).all(axis=-1).sum() 
                    interPixTally = (maskedSliceLabel == (0,255,255)).all(axis=-1).sum() 
                    smallPixTally = (maskedSliceLabel == (0,255,0)).all(axis=-1).sum() 

                    tallies = [latPixTally,interPixTally,smallPixTally]
                    winner = tallies.index(max(tallies))

                    #cv2.imwrite("f/labelIso_"+str(l)+".png",labelIsolation)
                    #cv2.imwrite("f/labelIsoM_"+str(l)+".png",cv2.cvtColor(maskedSliceLabel, cv2.COLOR_RGB2BGR))

                    #add to color corrected version
                    correctedColorSlice[np.where(labels == [l])] =  subtypeValues[winner]
            
            #take the center pixel and re-run the CC process
            centerPixColorSlice = correctedColorSlice[:, int(correctedColorSlice.shape[1]/2):int(correctedColorSlice.shape[1]/2)+1,:]
            #cv2.imwrite("slices/thick/correctedCol_"+str(i).zfill(3)+".png",cv2.cvtColor(correctedColorSlice, cv2.COLOR_RGB2BGR))
            #cv2.imwrite("slices/thick/correctedCol_CenterPix_"+str(i).zfill(3)+".png",cv2.cvtColor(centerPixColorSlice, cv2.COLOR_RGB2BGR))

            ret, binSlice = cv2.threshold(centerPixColorSlice, 240, 255, cv2.THRESH_BINARY)

            numberOfLabels, labels, stats, centroids = cv2.connectedComponentsWithStats(cv2.cvtColor(binSlice, cv2.COLOR_RGB2GRAY))
            #print("Processing CCs on single pix slice", i)
            for l in range(1,numberOfLabels):
                cent = centroids[l]
                color = centerPixColorSlice[int(cent[1]),int(cent[0])].tolist()
                subtype = ''
                if(color==[255,0,255]):
                    subtype = "lateral"
                elif(color==[0,255,255]):
                    subtype = "intermediate"
                elif(color==[0,255,0]):
                    subtype = "small"

                #put this component with a tag for the subtype.
                typedComponentsSlice.append([subtype, stats[l],centroids[l]])
            
            typedComponents.append(typedComponentsSlice)
        return typedComponents


    def measureSubtypes(self, subtypeComponentsSlices, validSliceList = []):

        latLatDist_SliceAverages = []
        smallInterCountBetweenLats_SliceAverages = []
        interCountBetweenLats_SliceAverages = []
        smallInterCenterCenterDist_SliceAverages = []
        lateralWidth_SliceAverages = []
        smallInterWidth_SliceAverages = []

        if(len(validSliceList)==0):
            validSliceList = [True]*len(subtypeComponentsSlices)

        for s,slice in enumerate(subtypeComponentsSlices):

            latLatDists = []
            smallInterCountsBetweenLats = []
            interCountsBetweenLats = []
            smallInterCenterCenterDists = []
            lateralWidths = []
            smallInterWidths = []

            if(validSliceList[s]==True):

                for i,component in enumerate(slice):
                    subtype, stats, centroid = component 
                    width = stats[cv2.CC_STAT_AREA] / 188.9764
                    if(subtype=="lateral"):        
                        lateralWidths.append(width)
                        if(i < len(slice)-1):
                            currentBottom = stats[cv2.CC_STAT_TOP] + stats[cv2.CC_STAT_HEIGHT]

                            for n in range(i+1, len(slice)):
                                if(slice[n][0]=="lateral"): #found a matching lateral pair

                                    #get edge-edge distance between 2 laterals
                                    neighborTop = slice[n][1][cv2.CC_STAT_TOP]
                                    latLatDist = (neighborTop - currentBottom)/188.9764
                                    latLatDists.append(latLatDist)

                                    smallCount = 0
                                    interCount = 0

                                    for c in range(i+1, n):
                                        if(slice[c][0]=="small"):
                                            smallCount+=1
                                        elif(slice[c][0]=="intermediate"):
                                            interCount+=1
                                    
                                    #get number of smalls and intermediates between 2 laterals 
                                    smallInterCountsBetweenLats.append(smallCount + interCount)

                                    #get number of intermediates between 2 laterals
                                    interCountsBetweenLats.append(interCount)
                                    break

                    if(subtype=="small" or subtype=="intermediate"):
                        smallInterWidths.append(width)
                        if(i < len(slice)-1):
                            currentPosition = centroid[1]
                            neighbor = slice[i+1]
                            if(neighbor[0]=="small" or neighbor[0]=="intermediate"):
                                #measure dist
                                neighborPosition = neighbor[2][1] 
                                centerCenterDist = (neighborPosition - currentPosition)/188.9764
                                smallInterCenterCenterDists.append(centerCenterDist)

            if(len(latLatDists)!=0):
                latLatDistAvg = np.mean(latLatDists)
                latLatDist_SliceAverages.append(latLatDistAvg)

            if(len(smallInterCountsBetweenLats)!=0):
                smallInterCountBetweenLatsAvg = np.mean(smallInterCountsBetweenLats)
                smallInterCountBetweenLats_SliceAverages.append(smallInterCountBetweenLatsAvg)

            if(len(interCountsBetweenLats)!=0):
                interCountBetweenLatsAvg = np.mean(interCountsBetweenLats)
                interCountBetweenLats_SliceAverages.append(interCountBetweenLatsAvg)

            if(len(smallInterCenterCenterDists)!=0):
                smallInterCenterCenterDistAvg = np.mean(smallInterCenterCenterDists)
                smallInterCenterCenterDist_SliceAverages.append(smallInterCenterCenterDistAvg)

            if(len(lateralWidths)!=0):
                lateralWidthAvg = np.mean(lateralWidths)
                lateralWidth_SliceAverages.append(lateralWidthAvg)

            if(len(smallInterWidths)!=0):
                smallInterWidthAvg = np.mean(smallInterWidths)
                smallInterWidth_SliceAverages.append(smallInterWidthAvg)

        validSlicesThresh = int(len(subtypeComponentsSlices)/2)

        print("valid threshold:", validSlicesThresh)
        print("valid counts:", len(latLatDist_SliceAverages), len(interCountBetweenLats_SliceAverages), 
              len(smallInterCountBetweenLats_SliceAverages), len(smallInterCenterCenterDist_SliceAverages),
              len(lateralWidth_SliceAverages), len(smallInterWidth_SliceAverages))


        if(len(latLatDist_SliceAverages)>=validSlicesThresh):
            averagelatLatSpace = np.mean(latLatDist_SliceAverages)
        else: averagelatLatSpace = ''

        if(len(interCountBetweenLats_SliceAverages)>=validSlicesThresh):
            averageInterCountBetweenLats = np.mean(interCountBetweenLats_SliceAverages)
        else: averageInterCountBetweenLats = ''

        if(len(smallInterCountBetweenLats_SliceAverages)>=validSlicesThresh):
            averageSmallInterCountBetweenLats = np.mean(smallInterCountBetweenLats_SliceAverages)
        else: averageSmallInterCountBetweenLats = ''

        if(len(smallInterCenterCenterDist_SliceAverages)>=validSlicesThresh):
            averageSmallInterCenterCenterDist = np.mean(smallInterCenterCenterDist_SliceAverages)
        else: averageSmallInterCenterCenterDist = ''

        if(len(lateralWidth_SliceAverages)>=validSlicesThresh):
            averageLateralWidth = np.mean(lateralWidth_SliceAverages)
        else: averageLateralWidth = ''

        if(len(smallInterWidth_SliceAverages)>=validSlicesThresh):
            averageSmallInterWidth = np.mean(smallInterWidth_SliceAverages)
        else: averageSmallInterWidth = ''

        #print("Average Lateral-Lateral Space (edge-to-edge): ", averagelatLatSpace)
        #print("Average Intermediate Veins Between Lateral Pair: ",  averageInterCountBetweenLats)
        #print("Average Small+Intermediate Veins Between Lateral Pair: ",  averageSmallInterCountBetweenLats)
        #print("Average Small/Inter Dist (center-to-center): ", averageSmallInterCenterCenterDist)

        return [averagelatLatSpace, averageInterCountBetweenLats, averageSmallInterCountBetweenLats,  averageSmallInterCenterCenterDist, averageLateralWidth, averageSmallInterWidth]

class VeinType():
    def __init__(self, name, binaryMask, colorMask, labelCount, labelImage, stats, centroid):
        self.name = name
        self.binaryMask = binaryMask
        self.colorMask = colorMask
        self.count = labelCount
        self.labelImage = labelImage
        self.stats = stats
        self.centroid = centroid

if __name__ == "__main__":
    main()

