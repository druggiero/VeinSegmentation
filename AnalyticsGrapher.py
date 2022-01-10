import matplotlib.pyplot as plt
from matplotlib import style

style.use("ggplot")

modelName= "model-1614047621"

def createGraph(model):
    file = open("model.log", "r").read().split('\n')

    times = []
    inAccuracies = []
    inLosses = []

    outAccuracies = []
    outLosses = []


    for line in file:
        if model in line:
            name, timestamp, epoch, inAcc, inLoss, outAcc, outLoss = line.split(",")
            times.append(float(timestamp))
            inAccuracies.append(float(inAcc))
            inLosses.append(float(inLoss))
            outAccuracies.append(float(outAcc))
            outLosses.append(float(outLoss))
            

    logGraph = plt.figure()

    ax1 = plt.subplot2grid((2,1), (0,0))
    ax2 = plt.subplot2grid((2,1), (1,0), sharex = ax1)

    ax1.plot(times, inAccuracies, label="inAcc")
    ax1.plot(times, outAccuracies, label="outAcc")
    ax1.legend(loc=2)

    ax2.plot(times, inLosses, label="inLoss")
    ax2.plot(times, outLosses, label="outLoss")
    ax2.legend(loc=2)

    plt.show()

createGraph(modelName)
