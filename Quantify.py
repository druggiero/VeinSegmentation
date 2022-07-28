#Run Mask Quantification on all collected Masks
import os
import cv2
import numpy as np


def main():
    maskQuantifier = MaskQuantifier()

    #maskQuantifier.quantify("testPairs/0000.png")

    #if (os.path.isfile("phenotyping.csv")==False):
    o = open("phenotyping.csv", "w")
    o.write("SortNum,  Leaf, Section, Sample, IntermediateCount, TransverseCount \n")
    o.close()


    sampleDirectoryList = []

    for root, lineDir, files in os.walk("VeinImages", topdown=False):
        for l in lineDir:
            if "Sheath"  in l or "Blade" in l:
                sampleDirectoryList.append(os.path.join(root, l))

    print(sampleDirectoryList)

    #need a fancier sampleID, depends on file structure
    outFile = open("phenotyping.csv", "a")

    for directory in sampleDirectoryList:
        print("Now processing directory:", directory) 
        maskDir = directory + "/Masks" 
        print("maskDir", maskDir)

        directoryParts = directory.split("\\")
        print(directoryParts)

        for mask in os.listdir(maskDir):
            if(mask.endswith(".png")):
                print(mask)
                pheno = maskQuantifier.quantify(maskDir +"/" + mask)
                print(pheno)
                
                outFile.write(directoryParts[-3]  + ","+ directoryParts[-2][-4:] + "," + directoryParts[-1] + "," + mask+ "," + str(pheno[0]) + "," + str(pheno[1]) + "\n")


    outFile.close()



class MaskQuantifier():
    
    def __init__(self):
        self.whatever = 10

    def quantify(self, inMask):
        mask = cv2.imread(inMask, cv2.IMREAD_COLOR)
        #mask = cv2.imread(inMask, cv2.IMREAD_GRAYSCALE)
        #print(mask[0].tolist())
        
        #BGR
        lateral  = self.isolateClass("Lateral", [255,0,255], mask)
        primaryIntermediate = self.isolateClass("Primary Intermediate", [255, 255, 0], mask)
        smallIntermediate = self.isolateClass("Small Intermediate", [0,255,0], mask)
        transverse = self.isolateClass("Transverse", [255,0,0], mask)
        irregular = self.isolateClass("Irregular", [0,255,255], mask)
        outOfBounds = self.isolateClass("Out of Bounds", [0,128,255], mask)
        
        #when characterizing intervenary stuff..
        # gawd I guess you want to mask on everything without transverse?
        #or, maybe you're just interested in avg width or total area.
    
        #Not Vein(Intervenary) will be black, same as grasVIQ (0,0,0)
        
        ''' some random stuff for color instances
        label_hue = np.uint8(179*labelsImg/np.max(labelsImg))
        blank_ch = 255*np.ones_like(label_hue)
        labelsImg = cv2.merge([label_hue, blank_ch, blank_ch])

        # cvt to BGR for display
        labelsImg = cv2.cvtColor(labelsImg, cv2.COLOR_HSV2BGR)

        # set bg label to black
        labelsImg[label_hue==0] = 0
        '''
        #print(mask.dtype, mask.shape)
        #print(lateralVeins.colorMask.dtype, lateralVeins.colorMask.shape)

        pathParts = os.path.split(inMask)
        print(pathParts)
        #Probably need to move up a few directories when doing this for real.
        direc = pathParts[0]
        sampleID, ext = os.path.splitext(pathParts[1])

        intermediateCount = primaryIntermediate.count + smallIntermediate.count
        print("Intermediate Count:", intermediateCount)

        '''
        if (os.path.isfile("phenotyping.csv")==False):
            o = open("phenotyping.csv", "a")
            o.write("Sample, IntermediateCount \n")
            o.close()

        print(sampleID)
        #need a fancier sampleID, depends on file structure
        outFile = open("phenotyping.csv", "a")
        outFile.write(str(sampleID) + "," + str(intermediateCount) + "\n")
        outFile.close()
        '''

        display1 = np.concatenate((mask,lateral.colorMask, primaryIntermediate.colorMask), axis=1)
        display2 = np.concatenate((smallIntermediate.colorMask, transverse.colorMask, irregular.colorMask), axis=1)
        display1 = cv2.resize(display1, (900,300), interpolation = cv2.INTER_AREA)
        display2 = cv2.resize(display2, (900,300), interpolation = cv2.INTER_AREA)
        
        display = np.concatenate((display1, display2), axis=0)
        cv2.imshow('Mask', display)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        return [intermediateCount, transverse.count]


    def isolateClass(self, name, inColor, multiMask):
        classMask = np.zeros((600,600,3), dtype=np.uint8)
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

