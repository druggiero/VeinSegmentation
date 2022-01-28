#

#cool idea: a double network, one which works on patches and one which works on scaled down versions of whole images. 

import cv2

print("Patch Extraction")

inMask = "0004_01_a_mask.png"
inImg = "0004_01_a_RAW_ch00.tif"


mask = cv2.imread(inMask, cv2.IMREAD_COLOR)
img = cv2.imread(inImg, cv2.IMREAD_COLOR)


scale = 0.75

newWidth = int(img.shape[1] * scale)
newHeight = int(img.shape[0] * scale)

resizeDimensions = (newWidth,newHeight)
resizedImg = cv2.resize(img, resizeDimensions, interpolation = cv2.INTER_AREA)
resizedMask = cv2.resize(mask, resizeDimensions, interpolation = cv2.INTER_AREA)

patchSize = 700
overlap = 100
print(img.shape)

y1=0
x1=0

while(y1<resizedImg.shape[0]-patchSize):
    x1 = 0
    while(x1<resizedImg.shape[1]-patchSize):
        x2=x1+patchSize
        y2=y1+patchSize

        croppedImg = resizedImg[y1:y2,x1:x2]
        croppedMask = resizedMask[y1:y2,x1:x2]

        #note: filename is y,x
        cv2.imwrite("Samples/"+str(y1) +"," + str(x1)+".png",croppedImg)
        cv2.imwrite("Masks/"+str(y1) +"," + str(x1)+"_mask.png",croppedMask)
        
        x1 = x2-overlap
    y1 = y2-overlap
    
