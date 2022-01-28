from Network import VeinSegmentationUNet
import torch
from torch._C import device
import torch.optim as optim
import torch.nn as nn
import itertools
from tqdm import tqdm
from Main import collapseNetworkProbs, labelsToColorMask, outputImgPair
import torchvision.transforms.functional as TF


class Trainer():
    def __init__(self, network, trainDataLoader, validationDataLoader, device):
        self.network = network
        self.optimizer = optim.Adam(network.parameters(), lr = 0.0005)
        self.lossFunction = nn.CrossEntropyLoss() 
        self.trainingLoader = trainDataLoader
        self.validationLoader = validationDataLoader
        self.device = device


        self.dummyImages = []
        for i in range(5):
            self.dummyImages.append(self.validationLoader.dataset.__getitem__(i)[0].unsqueeze(0))

    def forwardPass(self, samples, masks, train=False):
        if train:
            #zero the gradient
            self.network.zero_grad() #should be the same as self.optimizer.zero_grad()
            
        modelOutputs = self.network(samples)
        #print("target batch? ", masks, masks.shape)
        #print("model Outputs !", modelOutputs, modelOutputs.shape)

        #I think that maybe I have to get rid of the "channel" dimension for the target...
        #can use squeeze to remove all dimensions of 0
        unsq = False
        if(masks.size(0)==1):
            unsq = True
        masks = masks.squeeze()
        if(unsq):
            masks = masks.unsqueeze(0) #in case the mini-batch size ends up at just 1
        loss = self.lossFunction(modelOutputs, masks.long())

        #accuracy metric currently very simple: just the number of correct pixels/total pixels
        #more complicated: dice accuracy
        accuracy = None
        if(not train):
            accuracy = 0
            for i, output in enumerate(modelOutputs):
                integerLabels, confidenceTensor = collapseNetworkProbs(output)
                sameValueSum = torch.sum(integerLabels == masks[i])
                accuracy = accuracy + (sameValueSum.item() / (output.size(1)*output.size(2)))
            #calculating average accuracy across minibatch (probs validation minibatch)
            accuracy = accuracy / len(modelOutputs)

        if train:
            loss.backward()
            self.optimizer.step()

        return accuracy, loss


    def train(self):

        self.validateFull()

        torch.set_grad_enabled(True) #enable the gradient
        self.network.train() #put network in train mode

        epochs = 20

        for e in range(epochs):
            self.outputDummyImages(e)
            print("COMMENCING EPOCH: ", e)
            print("------------------")
            for batch in tqdm(self.trainingLoader):
                samples, masks = batch
                #is this the right place to send batch to gpu??         
                inSampleAccuracy, inSampleLoss = self.forwardPass(samples.to(self.device), masks.to(self.device), train=True)
                #print("\n meaningless acc:", accuracy, "loss", loss)
            outSampleAccuracy, outSampleLoss = self.validateChunk()
            print("EPOCH "+ str(e) + " COMPLETE.")
            print("\nLast In-Sample Loss: ", inSampleLoss)
            print("Validation Chunk Avg. Accuracy: ", outSampleAccuracy, "\nValidation Chunk Loss: ", outSampleLoss)
            #in addition to tracking accuracy and loss here, you should also output the validation images!
            #make a function for "validate specific dummy images..."

            print("------------------")
        
        self.outputDummyImages(epochs)
        self.validateFull()

    def validateChunk(self):
        #validate on random portion of validation set.
        #used during training to evaluate how well the system is working on the testing set.

        validationBatch = iter(self.validationLoader).next()  #unsure if this is actually doing exactly what I want it to...is it random everytime? what happens when it runs out?
        valImgs, valMasks = validationBatch
        with torch.no_grad():
            validationAcc, validationLoss = self.forwardPass(valImgs.to(self.device), valMasks.to(self.device), train=False)
       
        return validationAcc, validationLoss

    
    def validateFull(self):
        
        self.network.eval()
        with torch.no_grad():
            avgValidationAccuracy = 0
            avgValidationLoss = 0
            print(len(self.validationLoader))
            for batch in tqdm(self.validationLoader):
                samples, masks = batch      
                validationAccuracy, validationLoss = self.forwardPass(samples.to(self.device), masks.to(self.device), train=False)
                avgValidationAccuracy = avgValidationAccuracy + validationAccuracy
                avgValidationLoss = avgValidationLoss + validationLoss

            avgValidationAccuracy = avgValidationAccuracy / len(self.validationLoader)
            avgValidationLoss = avgValidationLoss / len(self.validationLoader)

        print("FINAL VALIDATION RESULTS:")
        print("Average Validation Acc: ", avgValidationAccuracy, "\nAverage Validation Loss: ", avgValidationLoss)


 
    def outputDummyImages(self, e):
        with torch.no_grad():
            for ind, img in enumerate(self.dummyImages):
                dummyOut = self.network(img.to(self.device))[0]     
                integerLabels, confidenceTensor = collapseNetworkProbs(dummyOut)
                #fix this
                #outputImgPair(img[0], integerLabels.unsqueeze(0).detach().cpu(), "train_dummy_"+ str(ind) +"_"+str(e)+".png")  

                imgOut = TF.to_pil_image(integerLabels.detach().cpu())
                #imgOut.save("outputImages/dummyOutInt.png")
                imgOutRGB = labelsToColorMask(imgOut)
                imgOutRGB.save("outputImages/train_dummyOutRGB_"+str(ind) +"_"+str(e)+".png")
                TF.to_pil_image(img[0].detach().cpu()).save("outputImages/train_dummyOutRGB_"+str(ind) +"_"+str(e)+"_sample.png")



