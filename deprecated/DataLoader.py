#DataLoader class for bringing images into numpy arrays and pickling them.
#Note: they are not tensors yet. But could be save tensors as pickle files??
#could just use torch.save instead of numpy?

import os
import timeit
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch

class DataLoader():

    def __init__(self):

        self.imgWidth = 900
        self.imgHeight = 600
        
        self.sampleDirectoryList = []

        for root, lineDir, files in os.walk("VeinImages", topdown=False):
            for l in lineDir:
                if "Sheath"  in l or "Blade" in l:
                    self.sampleDirectoryList.append(os.path.join(root, l))
        
        fakeSamples = "VeinImages/FakeSet"
        
        #Just use fake set until we get this up and running, natch
        #masterDirectoryList = sampleDirectoryList
        self.masterDirectoryList = []
        self.masterDirectoryList.append(fakeSamples)
        
        print("-------\n")
        print("DataLoader engaged. \n")
        print("Master Directory List: ", self.masterDirectoryList, "\n")
        
        self.totalData = []
        self.trainingData = []
        self.validationData = []
      
    def makeTrainingData(self):
        print("We will pair images with masks and load them into numpy arrays. \n")
        currentTime = timeit.default_timer()

        #we're going to import masks from Masks folder. Each Sample should have corresponding mask, with _mask as the suffix.       
        for directory in self.masterDirectoryList:
            print("Now processing directory:", directory) 
            try:
                sampleDir = directory + "/Samples"
                maskDir = directory + "/Masks" 
                print("We see: \n", sampleDir, "\n", maskDir)
                print("Loading Images:")
                for imgIndex, file in enumerate(tqdm(os.listdir(sampleDir))):  #looping through files in directories
                    if(file.endswith((".png", ".jpg", ".tif"))):
                        try:
                            samplePath = os.path.join(sampleDir, file)  
                            sampleImg = cv2.imread(samplePath, cv2.IMREAD_GRAYSCALE) #for 1 channel
                            #img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            sampleImg = cv2.resize(sampleImg, (self.imgWidth, self.imgHeight))
                                                      
                            #plt.imshow(sampleImg, cmap="gray")
                            #plt.show()     
                            
                            #note: OpenCV couldn't read in gifs, used imagemagick commnad to convert to pngs
                            #mogrify -format png *.gif
                            maskPath = os.path.join(maskDir, os.path.splitext(file)[0]+"_mask" +".png")
                            maskImg = cv2.imread(maskPath, cv2.IMREAD_GRAYSCALE)
                            maskImg = cv2.resize(maskImg, (self.imgWidth, self.imgHeight))
                            #plt.imshow(maskImg, cmap="gray")
                            #plt.show()
                            
                            self.totalData.append([np.array(sampleImg), np.array(maskImg)])

                        except Exception as e:
                            print(str(e))
                            pass
                        
            except Exception as noLab:
                print(str(noLab))
                pass
                
        np.random.shuffle(self.totalData) #randomize the order of the training set.
        print()
        print("Total Number of Unique Samples:", len(self.totalData))
       
        #maybe you can think of a way to check data balance later, like checking proporation of pixels in each class
        '''
        print("How many samples of each category?")
        for category, count in enumerate(self.totalDataCounts):
            if(category>10):
                print(category, count)
        '''

        print("Saving one sample example: trainingExample.png \n")
        f = plt.figure(figsize=(6,3))
        f.add_subplot(1,2,1) #rows, cols, position of img.
        plt.imshow(self.totalData[0][0], cmap="gray")
        #plt.savefig("outputImages/yeet.png")
        
        f.add_subplot(1,2,2)
        plt.imshow(self.totalData[0][1], cmap="gray")
        plt.savefig("outputImages/trainingExample.png")
       
        #now divide into train/validation set.
        print("Now dividing into Training and Validation sets...")          
        validationSizePercentage = 0.2
        print("Breakdown: " + str(validationSizePercentage*100) + "% validation." )

        validationSize = int(len(self.totalData)*validationSizePercentage)

        self.trainingData = self.totalData[:-validationSize]
        self.validationData = self.totalData[-validationSize:]

        print("\nTrain Size:", len(self.trainingData ))
        print("Validation Size: ", len(self.validationData), "\n")
        
        #augment in memory
        print("Now augmenting training dataset...")      
        #I don't see any reason to augment the validation set.
        #using np.flip

        augmentedSamples = []
        for sample in self.trainingData:
            sampleH = [np.flip(sample[0], 1), np.flip(sample[1], 1)]
            sampleV = [np.flip(sample[0], 0), np.flip(sample[1], 0)]
            sampleHV = [np.flip(np.flip(sample[0], 1), 0), np.flip(np.flip(sample[1], 1), 0)]
            augmentedSamples.append(sampleH)
            augmentedSamples.append(sampleV)
            augmentedSamples.append(sampleHV)
        
        self.trainingData = self.trainingData + augmentedSamples
    
        print("Training Set now size", len(self.trainingData))
        
        #reshuffling both sets
        print("Reshuffling both datasets...\n")  
        np.random.shuffle(self.trainingData)
        np.random.shuffle(self.validationData)



        trainingDataTensor = torch.tensor()
        

        torch.save()

        #save separate train/validation sets.
        np.save("trainingData.npy", self.trainingData)
        np.save("validationData.npy", self.validationData)

       
        timeElapsed = timeit.default_timer() - currentTime
        #print("Images loaded, divided, augmented, and (numpy) pickled. Took " + str(timeElapsed) + " seconds. \n")
        print("Images loaded, divided, augmented, loaded into tensors, and saved. Took " + str(timeElapsed) + " seconds. \n")

