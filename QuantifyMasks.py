#Run Mask Quantification on all collected Masks
from MaskQuantifier import MaskQuantifier
import os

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