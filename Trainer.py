from Network import VeinSegmentationUNet
import torch
from torch._C import device #?
import torch.optim as optim
import torch.nn as nn
import itertools
from tqdm import tqdm
from Utils import *
import torchvision.transforms.functional as TF
import numpy as np
import math
import os
import datetime

class Trainer():
    def __init__(self, network, trainDataLoader, validationDataLoader, device, compartment = False ):
        self.device = device
        self.network = network
        if(compartment):
            learnRate = 0.00032
        else:
            learnRate = 0.0004
        self.optimizer = optim.Adam(network.parameters(), lr = learnRate)
        self.trainingLoader = trainDataLoader
        self.validationLoader = validationDataLoader
        
        self.comp = compartment
        if (not compartment):
            self.classNum = 7
        else:
            self.classNum = 4

        print("~Calculating Class Weights~\n")
        self.classWeights = self.calculateClassWeights(self.trainingLoader)
        print("\nTraining Class Weights:", self.classWeights, '\n')
        print("\nValidation Class Weights:", self.calculateClassWeights(self.validationLoader), '\n')
        self.lossFunction = nn.CrossEntropyLoss(weight=self.classWeights) 

        startTime = datetime.datetime.now()
        self.timeStamp = startTime.strftime("%m.%d.%y_%I.%M%p")

        if(compartment):
            self.modelDir = "SavedModels/Compartment/"
            self.outImgDir = "OutputImages/Compartment"
            self.modelName = "compartmentModel_"
            self.labelsToMask = labelsToCompartmentMask
        else:
            self.modelDir  = "SavedModels/Vein/"
            self.outImgDir = "OutputImages/Vein"
            self.modelName="veinNetModel_"
            self.labelsToMask = labelsToColorMask

        os.makedirs(self.outImgDir, exist_ok=True)
        os.makedirs(self.modelDir+self.timeStamp, exist_ok=True)

        self.trainingLog = open(self.modelDir+ self.timeStamp + "/TrainingLog.txt", "w+") #w+ is write+read mode. modelLogTemp.txt gets overwritten every training cycle 
        self.trainingLog.write("Epoch"+"\t"+"InSampleLoss"+ "\t" + "OutSampleLoss" + "\t")
        self.trainingLog.write("InSamplePrecision" + "\t" + "OutSamplePrecision" + "\t")
        self.trainingLog.write("InSampleRecall " + "\t" + "OutSampleRecall " + "\t")
        self.trainingLog.write("InSamplePixelAcc" + "\t" + "OutSamplePixelAcc" + "\t")
        self.trainingLog.write("InSampleJaccardInd" + "\t" + "OutSampleJaccardInd" + "\t")
        self.trainingLog.write("InSampleDiceCoeff" + "\t" + "OutSampleDiceCoeff" + "\n")


        self.dummyImages = []
        for i in range(len(self.validationLoader.dataset)):
            self.dummyImages.append(self.validationLoader.dataset.__getitem__(i)[0].unsqueeze(0))

    def forwardPass(self, samples, masks, train=False, trackMetrics=True):
        if train:
            #zero the gradient
            self.network.zero_grad() #should be the same as self.optimizer.zero_grad()
        
        modelOutputs = self.network(samples)
        #print(modelOutputs.dtype)

        #print("target batch? ", masks, masks.shape)
        #print("model Outputs !", modelOutputs, modelOutputs.shape)

        #can use squeeze to remove all dimensions of 0
        unsq = False
        if(masks.size(0)==1):
            unsq = True
        masks = masks.squeeze()
        if(unsq):
            masks = masks.unsqueeze(0) #in case the mini-batch size ends up at just 1
        loss = self.lossFunction(modelOutputs, masks.long())
        #Consider: https://discuss.pytorch.org/t/unet-multiclass-segmentation-cross-entropy-softmax/113219
        #If using Pytorch Cross Entropy Loss, softmax not needed in network

        batchMetrics = []

        if(trackMetrics):       
            batchConfusionMatrix = np.zeros((self.classNum,self.classNum)).astype(int)
            for i, output in enumerate(modelOutputs):
                integerLabels = collapseNetworkProbs(output)
                sampleConfusionMatrix = self.calculateConfusionMatrix(integerLabels, masks[i], self.classNum)
                #print("\nSample ConfusionMatrix: \n ", sampleConfusionMatrix)

                '''                
                outmask = labelsToColorMask(TF.to_pil_image(masks[i].detach().cpu()))
                outmask.save("debugImages/dummyOutRGB_"+str(j) + str(b)+str(i)+".png")

                imgOut = TF.to_pil_image(integerLabels.detach().cpu())
                #imgOut.save("outputImages/dummyOutInt.png")
                imgOutRGB = labelsToColorMask(imgOut)
                imgOutRGB.save("debugImages/train_dummyOutRGB_"+str(i) +".png")
                TF.to_pil_image(samples[i].detach().cpu()).save("debugImages/train_dummyOutRGB_"+str(i) +"_sample.png")
                labelsToColorMask(TF.to_pil_image(masks[i].detach().cpu())).save("debugImages/train_dummyOutRGB_"+str(i) +"_mask.png")
                '''

                #sampleMetrics order: [precision, recall, pixelAccuracy, jaccardIndex, diceCoeff]
                #sampleMetrics = self.calculateMetrics(sampleConfusionMatrix)

                '''
                sameValueSum = torch.sum(integerLabels == masks[i])
                perPixelAccuracy = perPixelAccuracy + (sameValueSum.item() / (output.size(1)*output.size(2))) '''
                batchConfusionMatrix = batchConfusionMatrix + sampleConfusionMatrix #add the sample confusion matrix to the batch totals
                
            #print("\nBatch confusion matrix: \n", batchConfusionMatrix)
            #calculating accuracy metrics across minibatch (probs validation minibatch)
            batchMetrics = self.calculateMetrics(batchConfusionMatrix)

            
        if train:
            loss.backward()
            self.optimizer.step()

        return batchMetrics, loss


    def train(self):
        print("~STARTING METRICS~")
        startInMetrics, startInLoss = self.validate(evalTrainingSet=True)
        startOutMetrics, startOutLoss = self.validate()
        print("\nInSample Starting Loss: ", startInLoss)
        print("OutSample Starting Loss: ",  startOutLoss)
        print("\nIn-Sample Starting Metrics: ")
        for m in startInMetrics:
            print(m) 
        print("\nOut-Sample Starting Metrics: ")
        for m in startOutMetrics:
            print(m) 

        self.trainingLog.writelines([str(0)+"\t" ,str(startInLoss.item())+"\t", str(startOutLoss.item())+"\t"])
        for i in range(5):
            self.trainingLog.writelines([str(startInMetrics[i])+"\t", str(startOutMetrics[i])+"\t"])
        self.trainingLog.writelines(["\n"])
        
        torch.set_grad_enabled(True) #enable the gradient
        epochs = 200
        for e in range(epochs):
            self.outputDummyImages(e) 
            self.network.train() #put network in train mode

            print("------------------")
            print("COMMENCING EPOCH: ", str(e+1)+"/"+str(epochs) )
            print("------------------")
            lossTotal = 0
                     
            precisionMat = []
            recallMat = []
            pixelAccMat = []
            jaccardMat = []
            diceMat = []

            batchMetricMats = [precisionMat, recallMat, pixelAccMat, jaccardMat, diceMat]

            for batch in tqdm(self.trainingLoader):
                samples, masks = batch
                #this is the place to send batch to gpu       
                batchMetrics, batchLoss = self.forwardPass(samples.to(self.device), masks.to(self.device), train=True)
                lossTotal += batchLoss

                #store metric scores for each batch. Will take average once through full set of data
                
                for i in range(5):
                    batchMetricMats[i].append(batchMetrics[i][0]) #batchMetrics[i][0] <--[0] is grabbing just the scores for each class over the batch. Not using [1], which is the batch-level average
                
            #here we want an *average* insample accuracy and loss for the whole epoch, in order to compare on the epoch level to the outsample.

            avgPrecision = self.getMetricAvg(batchMetricMats[0])
            avgRecall = self.getMetricAvg(batchMetricMats[1])
            avgPixelAcc = self.getMetricAvg(batchMetricMats[2])
            avgJaccard = self.getMetricAvg(batchMetricMats[3])
            avgDice = self.getMetricAvg(batchMetricMats[4])

            inSampleMetrics = [avgPrecision, avgRecall, avgPixelAcc, avgJaccard, avgDice]
            inSampleLoss = lossTotal/len(self.trainingLoader)
                  
            print("\n~EPOCH "+ str(e+1) + " TRAINING COMPLETE~ \n")

            print("~VALIDATING~")
            outSampleMetrics, outSampleLoss = self.validate()

            print("\nInSample Loss: ", inSampleLoss)
            print("OutSample Loss: ", outSampleLoss)

            print("\nIn-Sample Metrics: ")
            for m in inSampleMetrics:
                print(m) 
            print("\nOutSample Metrics: ")
            for m in outSampleMetrics:
                print(m) 
                     
            self.trainingLog.writelines([str(e+1)+"\t" ,str(inSampleLoss.item())+"\t", str(outSampleLoss.item())+"\t"])
            for i in range(5):
                self.trainingLog.writelines([str(inSampleMetrics[i])+"\t", str(outSampleMetrics[i])+"\t"])
            self.trainingLog.writelines(["\n"])


            if(e>=6):
                torch.save(self.network.state_dict(), self.modelDir+self.timeStamp+"/"+self.modelName+str(e+1).zfill(3)+".pt")
                print("Saved " + self.modelName+str(e+1).zfill(3)+".pt")

            torch.cuda.empty_cache()

        
        self.outputDummyImages(epochs)
        self.validate()
        self.trainingLog.close()


    '''
    def validateChunk(self):
        #maybe don't even bother with this? Could just evaluate full validation set each epoch. Why not?
        #Porbably want to redo this... make validate Full an validate Chunk one function that takes size param
        #validate on random(?) portion of validation set. Single batch.
        #used during training to evaluate how well the system is working on the testing set.

        validationBatch = iter(self.validationLoader).next()  #unsure if this is actually doing exactly what I want it to...is it random everytime? what happens if/when it runs out?
        valImgs, valMasks = validationBatch
        with torch.no_grad():
            validationMetrics, validationLoss = self.forwardPass(valImgs.to(self.device), valMasks.to(self.device), train=False)
        return validationMetrics, validationLoss
    '''

    def validate(self, evalTrainingSet=False):  
        self.network.eval()
        with torch.no_grad():
            validationLossTotal = 0
           
            precisionMat = []
            recallMat = []
            pixelAccMat = []
            jaccardMat = []
            diceMat = []

            batchMetricMats = [precisionMat, recallMat, pixelAccMat, jaccardMat, diceMat]
            #print("# of Validation Batches:", len(self.validationLoader))

            loader = self.validationLoader
            if evalTrainingSet:
                loader = self.trainingLoader

            for batch in tqdm(loader):
                samples, masks = batch     
                validationBatchMetrics, validationBatchLoss = self.forwardPass(samples.to(self.device), masks.to(self.device), train=False)
                validationLossTotal  += validationBatchLoss
                #Want to average the various performance metrics across the batches
                #store metric scores for each batch. Will take average once through full set of data
                for i in range(5):
                    batchMetricMats[i].append(validationBatchMetrics[i][0])
    
            avgPrecision = self.getMetricAvg(batchMetricMats[0])
            avgRecall = self.getMetricAvg(batchMetricMats[1])
            avgPixelAcc = self.getMetricAvg(batchMetricMats[2])
            avgJaccard = self.getMetricAvg(batchMetricMats[3])
            avgDice = self.getMetricAvg(batchMetricMats[4])

            avgValidationMetrics = [avgPrecision, avgRecall, avgPixelAcc, avgJaccard, avgDice]
            avgValidationLoss = validationLossTotal  / len(loader)

        '''
        print("VALIDATION RESULTS:")
        print("Average Validation Loss: ", avgValidationLoss)
        print("Average Validation Metrics: ")

        print("Precision: ",  avgValidationMetrics[0])
        print("Recall: ",  avgValidationMetrics[1])
        print("Pixel-wise Accuracy: ",  avgValidationMetrics[2])
        print("Jaccard Index: ",  avgValidationMetrics[3])
        print("Dice Coefficient: ",  avgValidationMetrics[4])
        '''
        return avgValidationMetrics, avgValidationLoss
     
    def getMetricAvg(self, metricMat):
        #axis is 0 for columnwise averaging (finding average for each class)
        classAvg = np.nansum(metricMat,0)/np.count_nonzero(~np.isnan(metricMat),0)
        avgMetric = [classAvg.tolist(), np.nansum(classAvg)/np.count_nonzero(~np.isnan(classAvg))] #[avg for each class, avg across all (ignoring nans)]
        return avgMetric


    def outputDummyImages(self, e):
        self.network.eval()
        with torch.no_grad():
            for ind, img in enumerate(self.dummyImages[0:200]):
                dummyOut = self.network(img.to(self.device))[0]     
                integerLabels = collapseNetworkProbs(dummyOut)
                #fix this
                #outputImgPair(img[0], integerLabels.unsqueeze(0).detach().cpu(), "train_dummy_"+ str(ind) +"_"+str(e)+".png")  

                imgOut = TF.to_pil_image(integerLabels.detach().cpu())

     
                imgOutMask = self.labelsToMask(imgOut)
                imgOutMask.save( self.outImgDir+ "/train_"+str(ind) +"_"+str(e)+".png")
                if(e<1):
                    if(self.comp):
                        TF.to_pil_image(img[0].detach().cpu()).save( self.outImgDir+"/train_"+str(ind) +"_sample.png")
                    else:
                        TF.to_pil_image(img[0][0].detach().cpu()).save( self.outImgDir+"/train_"+str(ind) +"_sample.png")


    def calculateConfusionMatrix(self, prediction,  groundTruth, classNum):
        confusionMatrix = np.zeros((classNum,classNum))
        for predictedClass in range(classNum):
            whereClassPredicted = torch.where(prediction == predictedClass, True, False)
            for actualClass in range(classNum):
                whereClassGT = torch.where(groundTruth == actualClass , True, False)
                sum = torch.sum(torch.bitwise_and(whereClassPredicted , whereClassGT)).item()
                #print("Checking:", predictedClass, actualClass, "    Summy:", sum)
                confusionMatrix[predictedClass][actualClass] = sum
        return confusionMatrix.astype(int)


    def calculateMetrics(self, confusionMatrix):

        precision = []
        recall = []
        pixelAccuracy = []
        jaccardIndex = []
        diceCoeff = []

        predictedSums = np.sum(confusionMatrix, axis = 1)  #sum the rows
        actualSums = np.sum(confusionMatrix, axis = 0) #sum the columns
        hitSums = np.trace(confusionMatrix) #sum the diagonal

        #print("predictedSums: \n", predictedSums)
        #print("actualSums: \n", actualSums)

        total = np.sum(confusionMatrix)
        #print(total , 512*512)


        for classNum in range(confusionMatrix.shape[0]):    
            #print("\n\nClass: ", classNum)       
            truePos = confusionMatrix[classNum][classNum] #class was predicted correctly
            falsePos = predictedSums[classNum] - truePos #everytime class was predicted, but should have been something else
            trueNeg = hitSums - truePos # everytime class was was correctly not predicted
            falseNeg = actualSums[classNum] - truePos #everytime the class *should* have been predicted, but something else was predicted
    
       
            #print("truePos:", truePos, "\nfalsePos:", falsePos, "\ntrueNeg:", trueNeg, "\nfalseNeg:", falseNeg)

            classPrecision = truePos / float(truePos + falsePos)
            classRecall = truePos / float(truePos + falseNeg)
            classPixelAcc = (truePos + trueNeg) / float(truePos + trueNeg+ + falsePos + falseNeg)
            classJaccard = truePos / float(truePos + falsePos + falseNeg)
            classDice = (2 * truePos) / float((2*truePos) + falsePos + falseNeg)

            '''
            print("Class Precision: ", classPrecision)
            print("Class Recall: ", classRecall)
            print("Class PixelAcc:", classPixelAcc)
            print("Class Jaccard: ", classJaccard)
            print("Class Dice: ", classDice)
            '''

            '''
            if(not math.isnan(classPrecision)):
                precision.append(classPrecision)'''

            precision.append(classPrecision)
            recall.append(classRecall)
            pixelAccuracy.append(classPixelAcc)
            jaccardIndex.append(classJaccard)
            diceCoeff.append(classDice)
       
        #Now that all the metrics for each class are calculated, average across classes and include in metric list entry
        #if a value for a particular class is NaN, ignore it when calculating the average across classes.
        #Could alternatively set it to 1, but I am going to ignore it for now.
        
        precision = [precision,  np.nansum(precision)/np.count_nonzero(~np.isnan(precision))]
        #print("\nPrecision:", precision)
        recall = [recall, np.nansum(recall)/np.count_nonzero(~np.isnan(recall))]
        #print("Recall:", recall)
        pixelAccuracy = [pixelAccuracy, np.nansum(pixelAccuracy)/np.count_nonzero(~np.isnan(pixelAccuracy))]
        #print("PixelAcc:", pixelAccuracy)
        jaccardIndex = [jaccardIndex, np.nansum(jaccardIndex)/np.count_nonzero(~np.isnan(jaccardIndex))]
        #print("JaccardIndex:", jaccardIndex)
        diceCoeff = [diceCoeff, np.nansum(diceCoeff)/np.count_nonzero(~np.isnan(diceCoeff))]
        #print("DiceCoeff:", diceCoeff)
        return [precision, recall, pixelAccuracy, jaccardIndex, diceCoeff]


    def calculateClassWeights(self, dataLoader):
        classPixelCounts = torch.zeros(self.classNum)
        classPixelCounts = classPixelCounts.to(self.device)
        for batch in tqdm(dataLoader):
            samples, masks = batch
            masks = masks.to(self.device)
            for c in range(self.classNum):
                classOccurrences = torch.sum(torch.where(masks==c, True, False))
                classPixelCounts[c] += classOccurrences
        classWeights = 1 - (classPixelCounts / torch.sum(classPixelCounts))
        return classWeights