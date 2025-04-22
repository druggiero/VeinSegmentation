#use with discretion! Will delete files!

import os

modelDir = "05.15.24_03.17PM_143"
maskDirectory = "D:/Box/LeafImages/OutputMasks"

lastRealFam = "0592"
lastRealFile = "_02_b"

families = os.listdir(maskDirectory + "/" + modelDir)
print(families.index(lastRealFam))
print(families)

for family in os.listdir(maskDirectory + "/" + modelDir)[families.index(lastRealFam)+1:]:
    for file in os.listdir(maskDirectory + "/" + modelDir + "/" + family):
        if(file.endswith("phenotyping.csv")):
            print("removing: ", maskDirectory + "/" + modelDir +"/" + family + "/" + file)
            os.remove(maskDirectory + "/" + modelDir +"/" + family + "/" + file)
       