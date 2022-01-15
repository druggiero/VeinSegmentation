import cv2
inputImage = cv2.imread("VeinImages/0004_01_b_RAW_ch00.tif", cv2.IMREAD_GRAYSCALE)


#outputImage = cv2.adaptiveThreshold(inputImage,255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 0)
#outputImage = cv2.adaptiveThreshold(inputImage,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,11,2)
ret, outputImage = cv2.threshold(inputImage,90,255, cv2.THRESH_BINARY_INV)
cv2.imwrite("VeinImages/outputImage.tif", outputImage)