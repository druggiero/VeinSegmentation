import torch
from PIL import Image
import numpy as np

def collapseNetworkProbs(confidenceTensor):
    #use argmax on probabilityTensor to get indicies -- using dim = 0 to collapse Channel dimension
    #print("Confidence tensor:", confidenceTensor, confidenceTensor.shape)

    integerIndicies = torch.argmax(confidenceTensor, dim=0)
    #print("Int indicies: ", integerIndicies, integerIndicies.shape)

    #can use those indicies to get confidence score for the actual highest prediction. (currently don't return)
    #predictionScore = torch.gather(confidenceTensor, dim=0, index=integerIndicies.unsqueeze(dim=0))
    #predictionScore = predictionScore.squeeze()

    #del confidenceTensor  #test when you get a chance

    integerIndicies = integerIndicies.to(torch.uint8)
    #print("confidence tensor: ", confidenceTensor, confidenceTensor.shape)

    return integerIndicies


def labelsToColorMask(classLabelImg):
    #go from integer class label img back to RGB mask image. Good for human understanding!
    #takes in PIL image, outputs PIL image.

    classLabelArray = np.array(classLabelImg)

    colorMask = np.zeros((classLabelArray.shape[0],classLabelArray.shape[1], 3), dtype=np.uint8)
    colorMask[np.where(classLabelArray == [0])] = [0,0,0] #actually redundant, it is already full of zeros
    colorMask[np.where(classLabelArray == [1])] = [255,128,0]
    colorMask[np.where(classLabelArray == [2])] = [255,0,255]

    colorMask[np.where(classLabelArray == [3])] = [0,255,255] #primary intermediates, cyan
    colorMask[np.where(classLabelArray == [4])] = [255,255,255] #'secondary' intermediates, white
    colorMask[np.where(classLabelArray == [5])] = [0,255,0]  #small intermediates, green
    colorMask[np.where(classLabelArray == [6])] = [0,0,255]  #transverse, blue
    colorMask[np.where(classLabelArray == [7])] = [255,255,0] #fusion/anastomosis, yellow


    return Image.fromarray(colorMask)

