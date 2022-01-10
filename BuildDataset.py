# use to traverse collected image file structure, build into simpler dataset structure for training.
#this way, we can keep separate versions of our dataset with different lengths, as our amount of masks increases
#and can start new versions once we start including masks not made with GrasViq.
#but will this retain the info from the accession/sample/blade etc.? idkdkdkidk.


#is this even necessary??????
# I can't decide.................................
#what about adult vs. juveniles...ahahahahahahhahhahhahhazhahah

#Brilliant idea: keep metrics during the building stages. Then, output in info file for each bundled dataset.
#I.e., how many from adult, juvenile, accessions, blade, sheath, batches or something..., 
#doesn't really solve the whole: how many were made by grasVIQ, how many edited outputs of net, etc.
#and how to name them?


#YO: THis would probably be the place to construct your untouchable test set. 
#keep a list, a continuous list, of OG file paths. these files must not be included in the built training set, no matter when it is constructed
#the list must expand to be about 20% of the total number of image/mask pairs.
#eventually they can all be collected into an untouched test set...

#if you are worried about losing information, you could always record stuff in a CSV about each sample. To get better metrics about trouble categories.


import os

def main():

    print("Traversing Directories...")
    sampleDirectoryList = []
    for root, lineDir, files in os.walk("VeinImages", topdown=False):
        for l in lineDir:
            if "Sheath"  in l or "Blade" in l:
                sampleDirectoryList.append(os.path.join(root, l))

    #fakeSamples = "VeinImages/FakeSet"
    masterDirectoryList = sampleDirectoryList
    #masterDirectoryList = []
    #masterDirectoryList.append(fakeSamples)

    print("Master Directory List: ", masterDirectoryList, "\n")

      
if __name__ == "__main__":
    main()
