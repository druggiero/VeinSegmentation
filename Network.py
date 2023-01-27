import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

import matplotlib as mpl
from PIL import Image
import numpy as np

class VeinSegmentationUNet(nn.Module):
    def __init__(self):
        super().__init__() #inheriting from nn.Module by running its __init__

        self.downConv1 = self.doubleConv(1, 64)
        self.downConv2 = self.doubleConv(64, 128)
        self.downConv3 = self.doubleConv(128, 256)
        self.downConv4 = self.doubleConv(256, 512)
        self.downConv5 = self.doubleConv(512, 1024)
        
        #what other ways to do upconvs?
        self.upConv1 = nn.ConvTranspose2d(1024, 512, 2, 2)   #in_chans, out_chans, kernel, stride 
        self.upDoub1 = self.doubleConv(1024, 512)
        self.upConv2 = nn.ConvTranspose2d(512, 256, 2, 2)   
        self.upDoub2 = self.doubleConv(512, 256)
        self.upConv3 = nn.ConvTranspose2d(256, 128, 2, 2)   
        self.upDoub3 = self.doubleConv(256, 128)
        self.upConv4 = nn.ConvTranspose2d(128, 64, 2, 2)   
        self.upDoub4 = self.doubleConv(128, 64)
        
        #self.out = nn.Conv2d(64, 3, 1)  #outputs 3 channels...eventually will be more like 7
        self.out = nn.Conv2d(64, 8, 1)  #outputs 3 channels...eventually will be more like 7


    def doubleConv(self, inChannels, outChannels):
        doubConv = nn.Sequential(
            #padding of one: same padding. This is departure from UNET paper, which uses valid conv.
            #to use 5x5 kernel, set kernel to 5 and padding to 2
            #to use 3x3 kernel, set kernel to 3 and padding to 1

            #try padding_mode = 'replicate'
            nn.Conv2d(inChannels, outChannels, 3, 1, 1, bias=False, padding_mode ='replicate'), #inChans, outChans, kernelSize, stride, padding, bias (false b/c batchnorm)
            #using BatchNorm -- departure from paper. was published later
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True), #why the inplace?
            nn.Conv2d(outChannels, outChannels, 3, 1, 1, bias=False, padding_mode = 'replicate'),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True)
        )


        return doubConv

    
    def forward(self, d): 

        mpl.use("agg")
        colorMap = mpl.cm.get_cmap('viridis')

        #Down Convolutions/Encoder:
        d1 = self.downConv1(d)
        d = F.max_pool2d(d1, (2,2)) #max_pool2d: kernel_size, is size of window to take max over. stride default value is kernel_size
        

        '''
        dcopy  = d1.clone().detach()
        #normalize between 0-1 (for image visualization purposes only!!) 
        dcopy[0] -=  dcopy[0].min() 
        dcopy[0] /= dcopy[0].max()
        


        
        for i in range(64):
            #yesh = torch.clamp(dcopy[0][i], 0, 0.85)
            #outy =  TF.to_pil_image(yesh.cpu())
            outy =  TF.to_pil_image(dcopy[0][i].cpu())
            outy = np.array(outy)
            outy = colorMap(outy)
            outy = np.uint8(outy * 255)
            outy = Image.fromarray(outy)
            outy.save("Infer/FeatureMaps/wtf_" +str(i).zfill(3) + ".png")
        '''
            
        
        d2 = self.downConv2(d)
        d = F.max_pool2d(d2, (2,2))     

        '''
        dcopy  = d2.clone().detach()
        #normalize between 0-1 (for image visualization purposes only!!) 
        miny, maxy =  dcopy[0].min(), dcopy[0].max() 
        dcopy[0] = (dcopy[0] - miny)/(maxy-miny)
           

        
        for i in range(64):
            outy =  TF.to_pil_image(dcopy[0][i].clone().detach().cpu())
            outy = np.array(outy)
            outy = colorMap(outy)
            outy = np.uint8(outy * 255)
            outy = Image.fromarray(outy)
            outy.save("Infer/FeatureMaps/wtf2_" +str(i).zfill(3) + ".png")
        '''
        


        d3 = self.downConv3(d)
        d = F.max_pool2d(d3, (2,2))

        '''        
        dcopy  = d3.clone().detach()
        #normalize between 0-1 (for image visualization purposes only!!) 
        miny, maxy =  dcopy[0].min(), dcopy[0].max() 
        dcopy[0] = (dcopy[0] - miny)/(maxy-miny)

        
        for i in range(64):
            outy =  TF.to_pil_image(dcopy[0][i].clone().detach().cpu())
            outy = np.array(outy)
            outy = colorMap(outy)
            outy = np.uint8(outy * 255)
            outy = Image.fromarray(outy)
            outy.save("Infer/FeatureMaps/wtf3_" +str(i).zfill(3) + ".png")
        '''


        d4 = self.downConv4(d)
        d = F.max_pool2d(d4, (2,2))


        '''
        dcopy  = d4.clone().detach()
        #normalize between 0-1 (for image visualization purposes only!!) 
        miny, maxy =  dcopy[0].min(), dcopy[0].max() 
        dcopy[0] = (dcopy[0] - miny)/(maxy-miny)


        
        for i in range(64):
            outy =  TF.to_pil_image(dcopy[0][i].clone().detach().cpu())
            outy.save("Infer/FeatureMaps/wtf4_" +str(i).zfill(3) + ".png")
        
        '''
        
        d = self.downConv5(d)

        #Up Convolutions/Decoder:


        d = self.upConv1(d)
        d = self.upDoub1(torch.cat([d,d4], dim = 1)) #concatenate skip connection

        '''
        dcopy  = d.clone().detach()
        #normalize between 0-1 (for image visualization purposes only!!) 
        miny, maxy =  dcopy[0].min(), dcopy[0].max() 
        dcopy[0] = (dcopy[0] - miny)/(maxy-miny)

        
        for i in range(64):
            outy =  TF.to_pil_image(dcopy[0][i].clone().detach().cpu())
            outy = np.array(outy)
            outy = colorMap(outy)
            outy = np.uint8(outy * 255)
            outy = Image.fromarray(outy)
            outy.save("Infer/FeatureMaps/wtfU_" +str(i).zfill(3) + ".png")
        '''

        d = self.upConv2(d)
        d = self.upDoub2(torch.cat([d,d3], dim = 1))

        d = self.upConv3(d)
        d = self.upDoub3(torch.cat([d,d2], dim = 1))

        '''
        dcopy  = d.clone().detach()
        #normalize between 0-1 (for image visualization purposes only!!) 
        miny, maxy =  dcopy[0].min(), dcopy[0].max() 
        dcopy[0] = (dcopy[0] - miny)/(maxy-miny)

        
        for i in range(64):
            outy =  TF.to_pil_image(dcopy[0][i].clone().detach().cpu())
            outy = np.array(outy)
            outy = colorMap(outy)
            outy = np.uint8(outy * 255)
            outy = Image.fromarray(outy)
            outy.save("Infer/FeatureMaps/wtfU2_" +str(i).zfill(3) + ".png")
        '''

        d = self.upConv4(d)  
        d = self.upDoub4(torch.cat([d,d1], dim = 1))

        d = self.out(d)

        '''
        dcopy  = d.clone().detach()

        #normalize between 0-1 (for image visualization purposes only!!) 
        #dcopy[0] -=  dcopy[0].min() 
        #dcopy[0] /= dcopy[0].max()
        miny, maxy =  dcopy[0].min(), dcopy[0].max() 
        dcopy[0] = (dcopy[0] - miny)/(maxy-miny)

     

        
        for i in range(8):
            outy =  TF.to_pil_image(dcopy[0][i].cpu())
            outy = np.array(outy)
            outy = colorMap(outy)
            outy = np.uint8(outy * 255)
            outy = Image.fromarray(outy)
            outy.save("Infer/FeatureMaps/wtfUEND_" +str(i).zfill(3) + ".png")
        '''


        #d = d.flatten(start_dim=1) #flattening to get proper linear input size
        #print("Flattened size for linear layer input: ", d.shape)
        #after doing this, got 190848)
        
        return d
