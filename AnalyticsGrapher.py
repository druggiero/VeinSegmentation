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
    stopAtEpoch = 300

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
    l_ax.plot(epochs, inLosses, label="In-Sample Loss", linewidth=2)
    l_ax.plot(epochs, outLosses, label="Out-Sample Loss", linewidth=2)
    l_ax.legend(loc=1)
    l_ax.set_xlabel("Epochs")
    l_ax.set_ylabel("Loss")
    l_ax.set_title("Loss over Training Epochs")
    #lossPlot.suptitle('Super title')

    if(compartment==True):
        lossPlot.savefig("Figures/loss_compartment.pdf")
    else:
        lossPlot.savefig("Figures/loss_vein.pdf")


    #inDiceClass = [d[0] for d in inDices]
    #print(inDiceClass)

    dicePlot, d_ax = plt.subplots(1,3, num="Dice", sharey = True)
    dicePlot.tight_layout(pad=1.5)
    dicePlot.set_figwidth(24)
    dicePlot.set_figheight(7)

    d_ax[0].plot(epochs, [d[1] for d in inDices], label="In-Sample Avg Dice Coefficient", linewidth=2)
    d_ax[0].plot(epochs, [d[1] for d in outDices], label="Out-Sample Avg Dice Coefficient", linewidth=2)
    d_ax[0].set_title("In vs. Out-Sample Avg Dice Coefficient", fontsize=19)
    #d_ax[0].legend(bbox_to_anchor = (1,0), loc='lower left')
    d_ax[0].set_xlabel("Epochs", fontsize = 17)
    d_ax[0].tick_params(axis='both', which='major', labelsize=15)
    #d_ax[0].legend(bbox_to_anchor = (0.45,0.15), loc="lower left")
    d_ax[0].legend(loc=4, fontsize=14)


    if(compartment==False):
        
        d_ax[1].plot(epochs, [d[0][0] for d in outDices], '#000000', label="Not Vein", linewidth=2)
        d_ax[1].plot(epochs, [d[0][1] for d in outDices], '#FF8000' , label="Not Leaf", linewidth=2)
        d_ax[1].plot(epochs, [d[0][2] for d in outDices], '#FF00FF', label="Laterals", linewidth=2)
        d_ax[1].plot(epochs, [d[0][3] for d in outDices], '#00FFFF', label="Primary Intermediate", linewidth=2)
        d_ax[1].plot(epochs, [d[0][4] for d in outDices], '#00FF00', label="Small Intermediate", linewidth=2)
        d_ax[1].plot(epochs, [d[0][5] for d in outDices], '#0000FF', label="Transverse", linewidth=2)
        d_ax[1].plot(epochs, [d[0][6] for d in outDices], '#FFFF00', label="Fusion", linewidth=2)

        d_ax[1].set_title("Out-Sample Dice Coefficient by Class", fontsize=19)
        d_ax[1].yaxis.set_tick_params(labelbottom=True)
        #d_ax[1].legend(bbox_to_anchor = (0.65,0.15), loc="lower left")
        d_ax[1].legend(loc=4, fontsize=13)
        #d_ax[1].title.set_size(24)
        #d_ax[1].xaxis.label.set_size(20)
        #d_ax[1].yaxis.label.set_size(20)
        d_ax[1].set_xlabel("Epochs", fontsize = 17)
        d_ax[1].tick_params(axis='both', which='major', labelsize=15)
     
        
        d_ax[2].plot(epochs, [d[0][0] for d in inDices], '#000000', label="Not Vein", linewidth=2)
        d_ax[2].plot(epochs, [d[0][1] for d in inDices], '#FF8000', label="Not Leaf", linewidth=2)
        d_ax[2].plot(epochs, [d[0][2] for d in inDices], '#FF00FF', label="Lateral", linewidth=2)
        d_ax[2].plot(epochs, [d[0][3] for d in inDices], '#00FFFF',  label="Primary Intermediate", linewidth=2)
        d_ax[2].plot(epochs, [d[0][4] for d in inDices], '#00FF00', label="Small Intermediate", linewidth=2)
        d_ax[2].plot(epochs, [d[0][5] for d in inDices], '#0000FF', label="Transverse", linewidth=2)
        d_ax[2].plot(epochs, [d[0][6] for d in inDices], '#FFFF00', label="Fusion", linewidth=2)
        d_ax[2].tick_params(axis='both', which='major', labelsize=15)
        #d_ax[2].legend(bbox_to_anchor = (0.65,0.15), loc="lower left")
        d_ax[2].legend(loc=4, fontsize=13)



    elif(compartment==True):
        d_ax[1].plot(epochs, [d[0][0] for d in outDices], '#000000', label="Blade", linewidth=2)
        d_ax[1].plot(epochs, [d[0][1] for d in outDices], '#646464' , label="Auricle", linewidth=2)
        d_ax[1].plot(epochs, [d[0][2] for d in outDices], '#C8C8C8', label="Sheath", linewidth=2)
        d_ax[1].plot(epochs, [d[0][3] for d in outDices], '#FFFFFF', label="Background", linewidth=2)

        d_ax[1].set_title("Out-Sample Dice Coefficient by Class", fontsize=19)
        d_ax[1].yaxis.set_tick_params(labelbottom=True)
        #d_ax[1].xaxis.label.set_size(20)
        #d_ax[1].yaxis.label.set_size(20)
        d_ax[1].set_xlabel("Epochs", fontsize = 17)
        d_ax[1].tick_params(axis='both', which='major', labelsize=15)
        d_ax[1].legend(loc=4, fontsize=13)

        d_ax[1].set_facecolor('#E3E3E3')
        #d_ax[1].grid(False)
        
        d_ax[2].plot(epochs, [d[0][0] for d in inDices], '#000000', label="Blade", linewidth=2)
        d_ax[2].plot(epochs, [d[0][1] for d in inDices], '#646464', label="Auricle", linewidth=2)
        d_ax[2].plot(epochs, [d[0][2] for d in inDices], '#C8C8C8', label="Sheath", linewidth=2)
        d_ax[2].plot(epochs, [d[0][3] for d in inDices], '#FFFFFF',  label="Background", linewidth=2)
        d_ax[2].legend(loc=4, fontsize=13)



    d_ax[2].set_title("In-Sample Dice Coefficient by Class", fontsize=19)
    d_ax[2].yaxis.set_tick_params(labelbottom=True)
    d_ax[2].set_xlabel("Epochs", fontsize=17)
    
    if(compartment==True):
        dicePlot.savefig("Figures/dice_plot_compartment.pdf")
    else:
        dicePlot.savefig("Figures/dice_plot_vein.pdf")

    #fig_2, axs_2 = plt.subplots(3, 4)
    #axs_2[2, 3].plot(range(100))
    #fig_2.suptitle('Figure 2')

    #plt.show()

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

#createGraph("Compartment/04.19.24_05.39PM", compartment=True)
createGraph("Vein/05.15.24_03.17PM")