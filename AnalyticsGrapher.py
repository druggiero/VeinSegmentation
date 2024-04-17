import matplotlib.pyplot as plt
from matplotlib import style
import ast
import pandas as pd

style.use("ggplot")

def createGraph(modelDir, compartment=False):
    fileLines = open("SavedModels/"+modelDir+"/TrainingLog.txt", "r").read().split('\n')

    #figure out more elegant way to do this later
    '''
    dataStrings = [li.split("\t")[:-1] for li in fileLines if li != ""]
    columnNames = dataStrings[0]
    dataList = []
    for epochRecord in dataStrings[1:]:
        parsedRecord = [epoch, inLoss, outLoss, outPrecision, inRecall] 
        dataList.append(epochRecord)

    logDF = pd.DataFrame(data, columns=fileLines[0].split("\t"))
    print(logDF["InSampleLoss"])
    '''

    print("GRAPHING STUFF")

    epochs = []

    inLosses = []
    outLosses = []

    inPrecisions = []
    outPrecisions = []

    inRecalls = []
    outRecalls = []

    inPixelAccs = []
    outPixelAccs = []

    inJaccards = []
    outJaccards = []

    inDices = []
    outDices = []

    #stopAtEpoch = 85
    stopAtEpoch = 150

    for line in fileLines[2:stopAtEpoch+2]: #start at 3rd line (ind 2) because 1st (ind 0) is column names, 2nd line (ind 1) are starting metrics (not ALWAYS helpful to graph those)
        if line != "":
            columns = line.split("\t")
            epoch, inLoss, outLoss, inPrecision, outPrecision, inRecall, outRecall, inPixelAcc, outPixelAcc, inJaccard, outJaccard, inDice, outDice = columns[0:13]
            epochs.append(int(epoch))

            inLosses.append(float(inLoss))
            outLosses.append(float(outLoss))

            inPrecisions.append(float(parseMetricStringDump(inPrecision)[1]))
            outPrecisions.append(float(parseMetricStringDump(outPrecision)[1]))

            inRecalls.append(float(parseMetricStringDump(inRecall)[1]))
            outRecalls.append(float(parseMetricStringDump(outRecall)[1]))

            inPixelAccs.append(float(parseMetricStringDump(inPixelAcc)[1]))
            outPixelAccs.append(float(parseMetricStringDump(outPixelAcc)[1]))

            inJaccards.append(float(parseMetricStringDump(inJaccard)[1]))
            outJaccards.append(float(parseMetricStringDump(outJaccard)[1]))

            #inDices.append(float(parseMetricStringDump(inDice)[1]))
            #outDices.append(float(parseMetricStringDump(outDice)[1]))

            inDices.append(parseMetricStringDump(inDice))
            outDices.append(parseMetricStringDump(outDice))
            
    lossPlot, l_ax = plt.subplots(1, 1, num='Loss')
    l_ax.plot(epochs, inLosses, label="In-Sample Loss")
    l_ax.plot(epochs, outLosses, label="Out-Sample Loss")
    l_ax.legend(loc=1)
    l_ax.set_xlabel("Epochs")
    l_ax.set_ylabel("Loss")
    l_ax.set_title("Loss over Training Epochs")
    #lossPlot.suptitle('Super title')
    lossPlot.savefig("loss.pdf")


    #inDiceClass = [d[0] for d in inDices]
    #print(inDiceClass)

    dicePlot, d_ax = plt.subplots(1,3, num="Dice", sharey = True)
    dicePlot.tight_layout(pad=2.0)
    d_ax[0].plot(epochs, [d[1] for d in inDices], label="In-Sample Avg Dice Coefficient")
    d_ax[0].plot(epochs, [d[1] for d in outDices], label="Out-Sample Avg Dice Coefficient")
    d_ax[0].set_title("In vs. Out-Sample Avg Dice Coefficient")
    #d_ax[0].legend(bbox_to_anchor = (1,0), loc='lower left')
    d_ax[0].set_xlabel("Epochs")


    if(compartment==False):
        
        d_ax[1].plot(epochs, [d[0][0] for d in outDices], '#000000', label="Not Vein")
        d_ax[1].plot(epochs, [d[0][1] for d in outDices], '#FF8000' , label="Not Leaf")
        d_ax[1].plot(epochs, [d[0][2] for d in outDices], '#FF00FF', label="Laterals")
        d_ax[1].plot(epochs, [d[0][3] for d in outDices], '#00FFFF', label="Primary Intermediate")
        #d_ax[1].plot(epochs, [d[0][3] for d in outDices], '#00FFFF', label="Primary/Secondary Intermediates")
        #d_ax[1].plot(epochs, [d[0][4] for d in outDices], '#FFFFFF', label="Secondary Intermediates")
        d_ax[1].plot(epochs, [d[0][4] for d in outDices], '#00FF00', label="Small Intermediate")
        d_ax[1].plot(epochs, [d[0][5] for d in outDices], '#0000FF', label="Transverse")
        d_ax[1].plot(epochs, [d[0][6] for d in outDices], '#FFFF00', label="Fusion")

        d_ax[1].set_title("Out-Sample Dice Coefficient by Class")
        d_ax[1].yaxis.set_tick_params(labelbottom=True)
        d_ax[1].legend(bbox_to_anchor = (1,0), loc="lower left")
        #d_ax[1].title.set_size(24)
        #d_ax[1].xaxis.label.set_size(20)
        #d_ax[1].yaxis.label.set_size(20)
        d_ax[1].set_xlabel("Epochs")

        
        d_ax[2].plot(epochs, [d[0][0] for d in inDices], '#000000', label="Not Vein")
        d_ax[2].plot(epochs, [d[0][1] for d in inDices], '#FF8000', label="Not Leaf")
        d_ax[2].plot(epochs, [d[0][2] for d in inDices], '#FF00FF', label="Lateral")
        d_ax[2].plot(epochs, [d[0][3] for d in inDices], '#00FFFF',  label="Primary Intermediate")
        #d_ax[2].plot(epochs, [d[0][3] for d in inDices], '#00FFFF',  label="Primary/Secondary Intermediates")
        #d_ax[2].plot(epochs, [d[0][4] for d in inDices], '#FFFFFF', label="Secondary Intermediates")
        d_ax[2].plot(epochs, [d[0][4] for d in inDices], '#00FF00', label="Small Intermediate")
        d_ax[2].plot(epochs, [d[0][5] for d in inDices], '#0000FF', label="Transverse")
        d_ax[2].plot(epochs, [d[0][6] for d in inDices], '#FFFF00', label="Fusion")


    elif(compartment==True):
        d_ax[1].plot(epochs, [d[0][0] for d in outDices], '#000000', label="Blade")
        d_ax[1].plot(epochs, [d[0][1] for d in outDices], '#646464' , label="Auricle")
        d_ax[1].plot(epochs, [d[0][2] for d in outDices], '#C8C8C8', label="Sheath")
        d_ax[1].plot(epochs, [d[0][3] for d in outDices], '#FFFFFF', label="Background")

        d_ax[1].set_title("Out-Sample Dice Coefficient by Class")
        d_ax[1].yaxis.set_tick_params(labelbottom=True)
        d_ax[1].legend(bbox_to_anchor = (1,0), loc="lower left")
        #d_ax[1].title.set_size(24)
        #d_ax[1].xaxis.label.set_size(20)
        #d_ax[1].yaxis.label.set_size(20)
        d_ax[1].set_xlabel("Epochs")

        
        d_ax[2].plot(epochs, [d[0][0] for d in inDices], '#000000', label="Blade")
        d_ax[2].plot(epochs, [d[0][1] for d in inDices], '#646464', label="Auricle")
        d_ax[2].plot(epochs, [d[0][2] for d in inDices], '#C8C8C8', label="Sheath")
        d_ax[2].plot(epochs, [d[0][3] for d in inDices], '#FFFFFF',  label="Background")

        d_ax[1].set_facecolor("#93B2E8")


    d_ax[2].set_title("In-Sample Dice Coefficient by Class")
    d_ax[2].yaxis.set_tick_params(labelbottom=True)

    #d_ax[2].legend(loc="lower right")

    d_ax[2].set_xlabel("Epochs")
    
    dicePlot.savefig("dice_plot.png")

    #fig_2, axs_2 = plt.subplots(3, 4)
    #axs_2[2, 3].plot(range(100))
    #fig_2.suptitle('Figure 2')

    plt.show()

    '''
    ax1 = plt.subplot2grid((2,1), (0,0))
    ax2 = plt.subplot2grid((2,1), (1,0), sharex = ax1)

    ax1.plot(epochs, inDices, label="In-Sample Dice Coeff")
    ax1.plot(epochs, outDices, label="Out-Sample Dice Coeff")
    ax1.legend(loc=2)


    #consider shifting the inSample loss back 1/2 an epoch...as training loss is measured *during epoch*, validation loss totally after epoch is done.
    ax2.plot(epochs, inLosses, label="In-Sample Loss")
    ax2.plot(epochs, outLosses, label="Out-Sample Loss")
    ax2.legend(loc=2)
    '''

    '''
    plt.plot(epochs, inPixelAccs, label="In-Sample Pixel Acc")
    plt.plot(epochs, outPixelAccs, label="Out-Sample Pixel Acc")
    plt.legend(loc=1)
    '''
    

    #plt.savefig("SavedModels/"+logFile.strip(".txt") + ".png")
    #plt.show()


def parseMetricStringDump(metricString):
    metricString = metricString.replace("nan", "None")
    metricString = ast.literal_eval(metricString)
    return metricString

#createGraph("Vein/07.21.23_09.30PM")

createGraph("Compartment/01.05.24_10.21PM", compartment=True)