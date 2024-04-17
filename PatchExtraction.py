#idea: a double network, one which works on patches and one which works on scaled down versions of whole images. 
import cv2
import os

print("Patch Extraction")
print("Taking leaf images and masks and breaking up into patches for training.")

os.makedirs("TrainingPatches/Samples", exist_ok = True)
os.makedirs("TrainingPatches/Masks", exist_ok = True)
#os.makedirs("TrainingPatches/Compartments", exist_ok = True)


scale = 1.0
patchSize = 700
overlap = 0 #overlap 0 to prevent repeated areas in training set.


dataDirectory = "C:\\Users\\CornEnthusiast\\Box\\LeafImages\\TrainingSets\\AllClass"
sampleDirectory = dataDirectory + "/Samples"
maskDirectory = dataDirectory + "/Masks"
print("----------------------")        
print("Data Directory: ", dataDirectory)
print("Sample Directory: ", sampleDirectory)
print("Mask Directory: ", maskDirectory)

samplePaths = []
maskPaths = []   
#compartmentPaths = []     


for familyFolder in sorted(os.listdir(sampleDirectory)):  #looping through files in directories
    for file in sorted(os.listdir(sampleDirectory+"/" + familyFolder)):
        if(file.endswith((".png", ".jpg", ".tif"))):
            try:
                samplePath = os.path.join(sampleDirectory+"/" + familyFolder, file)  
                maskPath = os.path.join(maskDirectory+"/" + familyFolder, os.path.splitext(file)[0].split(".")[0]+"_mask" +".png")
                #compartmentPath = os.path.join(maskDirectory+"/" + familyFolder, os.path.splitext(file)[0].split(".")[0]+"_compartments_rescaled" +".png")
                
                samplePaths.append(samplePath)
                maskPaths.append(maskPath)
                #compartmentPaths.append(compartmentPath)
            except Exception as e:
                print(str(e))
                pass

#pathPairs = zip(samplePaths, maskPaths, compartmentPaths)
pathPairs = zip(samplePaths, maskPaths)

for pair in pathPairs:
    print(pair)

    #inMask = "0012_01_a_mask.png"
    #inImg = "0012_01_a.tif"

    #inImg, inMask, inComp = pair
    inImg, inMask = pair

    print("Now Processing: ")

    inImgName = inImg.split("\\")[-1]
    inMaskName = inMask.split("\\")[-1]
    #inCompName = inComp.split("\\")[-1]
    
    #print(inImgName, inMaskName, inCompName)
    print(inImgName, inMaskName, )

    mask = cv2.imread(inMask, cv2.IMREAD_COLOR)
    img = cv2.imread(inImg, cv2.IMREAD_COLOR) #why are you reading the img in as color? why not grayscale? what a mystery
    #comp = cv2.imread(inComp, cv2.IMREAD_COLOR)


    newWidth = int(img.shape[1] * scale)
    newHeight = int(img.shape[0] * scale)

    resizeDimensions = (newWidth,newHeight)



    resizedImg = cv2.resize(img, resizeDimensions, interpolation = cv2.INTER_NEAREST) #confirm for yourself that this makes sense for sample image. def should be NEAREST for masks.
    resizedMask = cv2.resize(mask, resizeDimensions, interpolation = cv2.INTER_NEAREST) #used to have INTER_AREA, but this wasn't giving hard edges in scaled down patches
    #resizedComp = cv2.resize(comp, resizeDimensions, interpolation = cv2.INTER_NEAREST)

    #add remainder-sized white padding to handle image edges, label as orange (not-leaf) class 
    paddingX = (patchSize - resizedImg.shape[1] % patchSize) 
    paddingY = (patchSize  - resizedImg.shape[0] % patchSize)  

    print(resizedImg.shape)

    resizedImg = cv2.copyMakeBorder(resizedImg, 0, paddingY, 0, paddingX, cv2.BORDER_CONSTANT, value = (255,255,255))
    resizedMask = cv2.copyMakeBorder(resizedMask, 0, paddingY, 0, paddingX, cv2.BORDER_CONSTANT, value = (0,128,255)) 
    #resizedComp = cv2.copyMakeBorder(resizedComp, 0, paddingY, 0, paddingX, cv2.BORDER_CONSTANT, value = (255,255,255)) 
    
    

    print(resizedImg.shape)


    y1=0
    x1=0


    while(y1<=resizedImg.shape[0]-patchSize):
        x1 = 0
        while(x1<=resizedImg.shape[1]-patchSize):
            x2=x1+patchSize
            y2=y1+patchSize

            croppedImg = resizedImg[y1:y2,x1:x2]
            croppedMask = resizedMask[y1:y2,x1:x2]
            #croppedComp = resizedComp[y1:y2, x1:x2]

            #note: filename is y,x
            cv2.imwrite("TrainingPatches/Samples/"+str(y1).zfill(5) +"," + str(x1).zfill(5)+"_"+inImgName.split(".")[0]+".png",croppedImg)
            cv2.imwrite("TrainingPatches/Masks/"+str(y1).zfill(5) +"," + str(x1).zfill(5)+"_"+inMaskName,croppedMask)
            #cv2.imwrite("TrainingPatches/Compartments/"+str(y1).zfill(5) +"," + str(x1).zfill(5)+"_"+inCompName,croppedComp)

            x1 = x2-overlap
        y1 = y2-overlap
        
    