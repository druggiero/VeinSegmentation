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

y1=1320
y2=y1+patchSize

x1=1430
x2=x1+patchSize

croppedImg = resizedImg[x1:x2, y1:y2]
croppedMask = resizedMask[x1:x2, y1:y2]

cv2.imshow("Cropped", croppedImg)
cv2.imshow("CroppedMask", croppedMask)
cv2.waitKey(0)