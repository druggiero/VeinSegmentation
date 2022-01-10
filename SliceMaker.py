print("Welcome to the SliceMaker 2000")

from tkinter import *
from tkinter import filedialog
from tkinter import simpledialog

import PIL
from PIL import ImageTk
from PIL import Image
#from PIL import ImageGrab
from PIL import ImageDraw
import os
import cv2
import subprocess
import time
import numpy as np

root = Tk()
root.title("Slice Maker 2000")
root.config(cursor="none")
root.update()

Image.MAX_IMAGE_PIXELS = None #Otherwise PIL thinks our images are suspiciously huge

openFilePath = filedialog.askopenfilename(initialdir=os.getcwd()+"/VeinImages")
pilImg = Image.open(openFilePath)
print("Opening " + openFilePath)
pilImg = pilImg.rotate(-90, expand=True)

directoryList = openFilePath.split("/")
vcIndex = directoryList.index("VeinSegmentation")
directoryJoin = "/".join(directoryList[vcIndex+1:])[:-4]

blade = True
veinPrompt = True

root.update()

'''code adusts selectionBox size depending on original image such that the size of the final slice is consistent'''
sBox = Image.open("selectionBox.png")
sBox.putalpha(70)
holder =sBox
rotVal = -90

origRatio = pilImg.width / pilImg.height

newsize = (1650,round(1650/origRatio))
smallImg = pilImg.resize(newsize)

scaleFactor = pilImg.width/1650

#resize small version of selection box here.
sBox = sBox.resize( (round(600/scaleFactor), round(600/scaleFactor)) )

tkImage = ImageTk.PhotoImage(smallImg)
tkSelectionBox = ImageTk.PhotoImage(sBox)
holder2 = tkSelectionBox

imaginaryPillow = ImageDraw.Draw(pilImg) #imaginary Pillow canvas

canvas = Canvas(root, width = 1650, height = smallImg.height)

root.geometry(str(1650)+"x"+str(smallImg.height)+"+100+10")
root.update()

canvas.create_image(0,0, anchor=NW, image=tkImage)
selectionBox = canvas.create_image(100,100, image = tkSelectionBox)

#hacky solution for starting off rotated...
sBoxR = sBox.rotate(rotVal, expand=True)
tkSelectionBox = ImageTk.PhotoImage(sBoxR)
holder2=tkSelectionBox
canvas.itemconfig(selectionBox, image=tkSelectionBox)    

#actually, it needs to check a file to see if the landmarks exist...
needsLandmarks= True
leafHalfPath, leafHalfFile =os.path.split(openFilePath)
leafHalfName, leafHalfExt = os.path.splitext(leafHalfFile)
#causing memory issues?

'''
if(not os.path.isdir(leafHalfPath+"/Landmarks")):
    os.mkdir(leafHalfPath+"/Landmarks")


if(os.path.isfile(leafHalfPath+"/Landmarks/" + leafHalfName + "_landmarks.txt")):
    landmarkFile = open(leafHalfPath +"/Landmarks/" + leafHalfName + "_landmarks.txt","r+")
    landmarkFileLines = landmarkFile.readlines()
    needsLandmarks = False
else:
    landmarkFile = open(leafHalfPath +"/Landmarks/" + leafHalfName + "_landmarks.txt","a")
'''


def getter(widget):
    screenBbox = canvas.bbox(selectionBox)
    x1 = screenBbox[0]*scaleFactor
    y1 = screenBbox[1]*scaleFactor
    x2 = screenBbox[2]*scaleFactor
    y2 = screenBbox[3]*scaleFactor
    
    croppedPil = pilImg.crop((x1,y1,x2,y2))
    #croppedPil.save("snooky1.png")
    croppedPil= croppedPil.rotate(-rotVal, expand=True)
    #croppedPil.save("snooky2.png")
    #final size of 600x600 for now
    x1 = (croppedPil.width/2) -  (600/2)
    y1 =(croppedPil.height/2) - (600/2)
    x2 = (croppedPil.width/2) +  (600/2)
    y2 =(croppedPil.height/2) + (600/2)
    croppedPil = croppedPil.crop((x1,y1,x2,y2))

    if(os.path.isdir(directoryJoin)==False):
        os.mkdir(directoryJoin)
    
    if(blade):
        dJoin = directoryJoin + "/Blade"
    else:
        dJoin = directoryJoin + "/Sheath"

    if(os.path.isdir(dJoin)==False):
       os.mkdir(dJoin)

    direc = dJoin

    if(os.path.isdir(direc)==False):
       os.mkdir(direc)


    files = os.listdir(direc)
    filesPNG = [f for f in files if ".png" in f]
    print(filesPNG)
    try:
        finalFile = sorted(filesPNG)[-1]
        print(finalFile)
        lastName = int(os.path.splitext(finalFile)[0])

    except:
        lastName = -1

    print(lastName)
    imageName = str(lastName+1).zfill(4)+".png"

    croppedPil.save(direc +"/"+ imageName)
    croppedPil.save("GrasVIQ-main/data/" + imageName)
    print("captured image: " + imageName)

    sampleCoords = open(direc+"/sampleCoords.txt", "a")
    sampleCoords.write(imageName[:-4]+","+str(mouseX)+","+str(mouseY)+"\n")
    sampleCoords.close()

    if(veinPrompt == True):
        capturedImageWindow = Toplevel(root)
        capturedImageWindow.title("Slice")
        capturedImageWindow.geometry("600x600")
        capturedImageWindow.lift()
        #capturedImageWindow.attributes("-topmost", True)
        tkSlice = ImageTk.PhotoImage(croppedPil)
        sliceCanvas = Canvas(capturedImageWindow, width = 600, height = 600)
        sliceCanvas.create_image(0,0, anchor=NW, image=tkSlice)
        sliceCanvas.pack()
        capturedImageWindow.update()

        grasVIQcmd = 'matlab -nosplash -nodesktop -r "cd GrasVIQ-main; GrasVIQ; exit;" '
        #os.system(grasVIQcmd)
        subprocess.run(grasVIQcmd, shell=True)

        name,ext = os.path.splitext(imageName)
        maskExists = os.path.isfile("GrasVIQ-main/data/GrasVIQ_Results/Label/" + name +"_mask.png")

        #note: 7797x19006 pixels, 22.97x55.99 mm was used to calculate px per um
        print("waiting for GrasViq's segmented file to appear...")
        while(not maskExists):
            maskExists = os.path.isfile("GrasVIQ-main/data/GrasVIQ_Results/Label/" + name +"_label.png")

        if(os.path.isdir(direc+"/Masks")==False):
            os.mkdir(direc+"/Masks")

        
        #print("GrasVIQ-main/data/GrasVIQ_Results/Label/" + name +"_label.png")

        imageLocation = direc +"/"+ imageName
        maskCurrentLocation = "GrasVIQ-main/data/GrasVIQ_Results/Label/" + name +"_label.png"
        maskEndLocation =  direc +"/Masks/"+name

        print(imageLocation)
        print(maskCurrentLocation)

        #shutil.copyfile("GrasVIQ-main/data/GrasVIQ_Results/Label/" + name +"_label.png", direc +"/Masks/"+name +"_mask.png")
        #r = os.rename("GrasVIQ-main/data/GrasVIQ_Results/Label/" + name +"_label.png", direc +"/Masks/"+name +"_mask.png")
        #print('Copying mask...', r)
        #time.sleep(10)
        #slashes are wrong direction:
        #p = subprocess.call(["move" ,"GrasVIQ-main/data/GrasVIQ_Results/Label/" + name +"_label.png ", maskLocation])


        #doesn't really help, but the sleep seemed to
        '''
        maskCopied = os.path.isfile(direc +"/Masks/"+ name +"_mask.png")
        while(not maskCopied):
            maskCopied = os.path.isfile(direc +"/Masks/"+ name +"_mask.png")
        '''

      
        print("GrasViq is done!")

        ready = False
        while(not ready):
            try:
                dummy = len(cv2.imread(maskCurrentLocation, cv2.IMREAD_COLOR) == None)
                print('Moving on...')
                ready = True
            except:
                continue

           
        ###Can use code like this if you decide to change the segmentation color for easier editing
        cvMask = cv2.imread(maskCurrentLocation, cv2.IMREAD_COLOR)
        cvMaskRecolor = cvMask.copy()
        print(cvMask.shape)

     
        #Lateral: bright magenta, (grasVIQ white)
        cvMaskRecolor[np.where((cvMask == [255, 255, 255]).all(axis=2))] = (255,0,255)
        #Small Intermediate: green (GrasVIQ 192 -> green)   
        cvMaskRecolor[np.where((cvMask == [192, 192, 192]).all(axis=2))] = (0,255,0)
        #Transverse blue (grasVIQ gray, 96)
        cvMaskRecolor[np.where((cvMask == [96, 96, 96]).all(axis=2))] = (255,0,0)
        #Irregular will be Orange (GrasVIQ  48-> orange)
        cvMaskRecolor[np.where((cvMask == [48, 48, 48]).all(axis=2))] = (0,128,255)
        
        #Primary Intermediate: teal (GrasVIQ does not label)  (BGR: 255, 255, 0)
        #Out of bounds: yellow: (0,255,255)
        #Not Vein will be black, same as grasVIQ (0,0,0)
        
        cv2.imwrite(maskCurrentLocation, cvMaskRecolor)
        cv2.imshow("yoo", np.array(cvMaskRecolor, dtype = np.uint8 ))
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        #os.system("magick identify " + imageLocation)
        #convert leaf slice to RGB, otherwise psd is messed up
        os.system('magick convert ' + imageLocation  +' -define png:color-type=2 ' +  imageLocation)
        #os.system("magick identify " + imageLocation)
        #os.system("magick identify " + maskCurrentLocation)
     
        #if(maskExists):
            #os.system("mspaint " + 'GrasVIQ-main\data\GrasVIQ_Results\Label\\' + name +"_label.png")
    
        capturedImageWindow.destroy()
        #you need imagemagick, gimp, and gotta add gimp to the path    
        os.system("magick convert " +  imageLocation +" " + maskCurrentLocation +  " ( -clone 0--1 -background none -flatten ) -insert 0 " +maskEndLocation+ ".psd")
        os.system("gimp-2.10 " + maskEndLocation+".psd") #open the two layer psd file in GIMP
        os.remove("GrasVIQ-main/data/" + imageName)
        try:
            os.remove("GrasVIQ-main/data/GrasVIQ_Results/Label/" + name +"_label.png")
        except:
            print(" can't remove GrasVIQ-main/data/GrasVIQ_Results/Label/" + name +"_label.png")


        capturedImageWindow.destroy()

    
def Capture(event):
    #print("started capturing image")
    getter(root)


def DropLandmark(event):
    #if there are no landmarks already saved, first right click drops inner-ligule landmark
    #2nd click drops outer-ligule landmark
    #maybe have some way to overwrite landmarks as well
    #and they should definitely show up on the image, no? but not such that they'd get sampled...
    #3rd end of blade
    #4th end of sheath
    print(event.x, event.y)
    '''
    if(needsLandmarks):
        landmarkFile.write(str(event.x) + "," + str(event.y)+"\n")
    '''

    #rotatedSelectionBox = sBox.rotate(45, expand=True)
    #tkSelectionBox2 = ImageTk.PhotoImage(rotatedSelectionBox)
    #senBox = canvas.create_image(500,500,image = 777y

def RotateCCW(event):
    global rotVal
    rotVal = rotVal +3
    #print(rotVal)
    global holder2
    sBoxR = sBox.rotate(rotVal, expand=True)
    #print(sBox.size)
    tkSelectionBox2 = ImageTk.PhotoImage(sBoxR)
    holder2=tkSelectionBox2
    canvas.itemconfig(selectionBox, image=tkSelectionBox2)
    #print("rotate CCW")
    
def RotateCW(event):
    global rotVal
    rotVal = rotVal -3
    #print(rotVal)
    global holder2
    sBoxR = sBox.rotate(rotVal, expand=True)
    #print(sBox.size)
    tkSelectionBox2 = ImageTk.PhotoImage(sBoxR)
    holder2=tkSelectionBox2
    canvas.itemconfig(selectionBox, image=tkSelectionBox2)    
    #print("rotate CW")

def MouseCoordinates(event):
    global mouseX, mouseY
    mouseX = event.x
    mouseY = event.y
    xy = (event.x, event.y) #get mouse coordinates
    #print(xy)
    root.after(15) #slight delay to stop graphical glitches
    canvas.coords(selectionBox, xy) #move selection box to mouse coords
    #print('box', canvas.bbox(selectionBox))   #corners of rectangle (untilted)

def ToggleBlade(event):
    global blade
    blade = not blade
    if(blade):
        print("Collecting Blade")
    else:
        print("Collecting Sheath")


class MyDialog(simpledialog.Dialog):
#http://www.java2s.com/Code/Python/GUI-Tk/Asimpledialogwithtwolabelsandtwotextfields.htm
    def body(self, master):

        Label(master, text="Sheath Veins:").grid(row=0)
        Label(master, text="Blade Veins:").grid(row=1)

        self.e1 = Entry(master)
        self.e2 = Entry(master)

        self.e1.grid(row=0, column=1)
        self.e2.grid(row=1, column=1)
        return self.e1 # initial focus

    def apply(self):
        first = self.e1.get()
        second = self.e2.get()
        print ("S:", first, "B:", second, "Total:", int(first)+int(second) )
        global veinCountResults
        veinCountResults = [first, second]

canvas.pack()
canvas.bind('<Motion>', MouseCoordinates)
canvas.bind('<Button-1>', Capture) #left click captures
canvas.bind('<Button-3>', DropLandmark)
root.bind('<q>', RotateCCW)
root.bind('<e>', RotateCW)
root.bind('<b>', ToggleBlade)
root.mainloop()
#landmarkFile.close()

