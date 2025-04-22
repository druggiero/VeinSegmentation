import cv2
import numpy as np
import math

#loads in as BGR
image = cv2.imread("./0003_01_a.png")


#helpful page on Sobel filter usage: https://theailearner.com/tag/cv2-sobel/

#image[np.where((image == (255,0,255)).all(axis=2))] = [255]

#lateralImage = cv2.inRange(image, (255,0,255), (255,0,255))  #currently just looking at laterals
lateralImage = cv2.inRange(image, (0,255,0), (0,255,0))  #currently just looking at laterals
cv2.imwrite("extract.png", lateralImage)

sobelX = cv2.Sobel(lateralImage, cv2.CV_64F,1,0, ksize=3)
#sobelX = np.absolute(sobelX) #use if you want *both* edges of vein. though I don't think this will give proper answer at arctan step
print("x done")
sobelY = cv2.Sobel(lateralImage, cv2.CV_64F, 0,1, ksize=3)
#sobelY = np.absolute(sobelY)
print("y done")

magnitude = np.sqrt(sobelX*sobelX + sobelY*sobelY)
cv2.imwrite("mag.png", magnitude)
magnitude = cv2.resize(magnitude,None,fx=0.5,fy=0.5)
magnitude = cv2.resize(magnitude,None,fx=2,fy=2)

direction = np.arctan2(sobelY, sobelX)   #can add * 180/np.pi to get degrees
#direction = cv2.resize(direction,None,fx=0.2,fy=0.2)


cv2.imwrite("sobelX.png", sobelX)
cv2.imwrite("sobelY.png", sobelY)

cv2.imwrite("magS.png", magnitude)
cv2.imwrite("dir.png", direction)


lined = image

for y in range(0, direction.shape[0],100):
    for x in range(0, direction.shape[1],16):
        
        endX = int(x + math.cos(direction[y,x])*magnitude[y,x])
        endY =  int(y + math.sin(direction[y,x])*magnitude[y,x])
        lined = cv2.line(image, (x,y), (endX, endY), (255,255,255), 6)

cv2.imwrite("lined.png", lined)


'''
lined2 = image
for x in range(0, direction.shape[1], 80):
    dirSum = 0
    magSum = 0
    for y in range(0, direction.shape[0]): 
        dirSum += direction[y,x]
        magSum += magnitude[y,x]
  
    endX = int(x + math.cos(dirSum)*magSum)
    endY =  int(y + math.sin(dirSum)*magSum)

    lined2 = cv2.line(image, (x,0), (endX, endY), (255,255,255), 35)

cv2.imwrite("lined2.png", lined2)
'''

#print(image)




