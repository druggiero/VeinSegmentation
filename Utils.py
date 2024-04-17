import torch
from PIL import Image
import numpy as np
import torchvision.transforms.functional as TF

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
    colorMask[np.where(classLabelArray == [1])] = [255,128,0]#not leaf, orange
    colorMask[np.where(classLabelArray == [2])] = [255,0,255]#lateral, magenta
    colorMask[np.where(classLabelArray == [3])] = [0,255,255] #primary intermediates, cyan
    colorMask[np.where(classLabelArray == [4])] = [0,255,0]  #small intermediates, green
    colorMask[np.where(classLabelArray == [5])] = [0,0,255]  #transverse, blue
    colorMask[np.where(classLabelArray == [6])] = [255,255,0] #fusion, yellow

    return Image.fromarray(colorMask)


    
def colorMaskToLabels(rawMask, oneHot = False):
    #transform to convert from RGB mask to single channel integer class labels.     
    #would be cool to have an extra flag to do classlabel -> one-hot encoding too. Just in case this is needed at some point (maybe with different loss functions?)

    rawMaskNP = np.asarray(rawMask)
    #note: for binary case, converting a grayscale PIL to a numpy array just puts it as 0 - 1 right off the bat, automatic class labels.

    #rgb
    classLabelMask = np.zeros((rawMaskNP.shape[0], rawMaskNP.shape[1]), dtype=np.uint8)

    classLabelMask[np.where((rawMaskNP == [0,0,0]).all(axis=2))] = [0] #not Vein (actually redundant, it is already full of zeros), black
    classLabelMask[np.where((rawMaskNP == [255,128,0]).all(axis=2))] = [1] #not leaf, orange
    classLabelMask[np.where((rawMaskNP == [255,0,255]).all(axis=2))] = [2] #lateral, magenta
    classLabelMask[np.where((rawMaskNP == [0,255,255]).all(axis=2))] = [3] #primary intermediates, cyan
    classLabelMask[np.where((rawMaskNP == [0,255,0]).all(axis=2))] = [4] #small intermediates, green
    classLabelMask[np.where((rawMaskNP == [0,0,255]).all(axis=2))] = [5] #transverse, blue
    classLabelMask[np.where((rawMaskNP == [255,255,0]).all(axis=2))] = [6] #fusion, yellow

    #classLabelMaskPIL = Image.fromarray(classLabelMask)
    #classLabelMaskPIL.save("outputImages/what.png")

    return classLabelMask

def labelsToCompartmentMask(classLabelImg):
    #go from integer class label img back to compartment mask image. 
    #takes in PIL image, outputs PIL image.

    classLabelArray = np.array(classLabelImg)

    colorMask = np.zeros((classLabelArray.shape[0],classLabelArray.shape[1]), dtype=np.uint8)
    colorMask[np.where(classLabelArray == [0])] = [0] #blade (black)
    colorMask[np.where(classLabelArray == [1])] = [100] #auricle (gray)
    colorMask[np.where(classLabelArray == [2])] = [200] #sheath (light gray)
    colorMask[np.where(classLabelArray == [3])] = [255] #not leaf, background (white)

    return Image.fromarray(colorMask)


    
def compartmentMaskToLabels(rawMask):
    #transform to convert from grayscale compartment mask to single channel integer class labels.     
    rawMaskNP = np.asarray(rawMask)

    classLabelMask = np.zeros((rawMaskNP.shape[0], rawMaskNP.shape[1]), dtype=np.uint8)

    classLabelMask[np.where(rawMaskNP == [0])] = [0] #blade(actually redundant, it is already full of zeros), black
    classLabelMask[np.where(rawMaskNP == [100])] = [1] #auricle, gray
    classLabelMask[np.where(rawMaskNP == [200])] = [2] #sheath, light gray
    classLabelMask[np.where(rawMaskNP == [255])] = [3] #background, white
    
    #classLabelMaskPIL = Image.fromarray(classLabelMask)
    #classLabelMaskPIL.save("classLabelTest.png")

    return classLabelMask



def findGPU():
    print("----------------------")
    print("FINDING GPU")
    print("----------------------")
    print("Currently running CUDA Version: ", torch.version.cuda)
    #pointing to our GPU if available
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("Running on GPU. Device: ", device)
    else:
        device = torch.device("cpu")
        print("Running on CPU. Device: ", device)

    return device


def saveTensor(filename, tensor):
    imgOut = TF.to_pil_image(tensor.squeeze().detach().cpu())
    imgOut.save(filename)