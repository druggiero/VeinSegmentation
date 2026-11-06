library(ggplot2)
library(tidyr)
library(dplyr)
library(DescTools)

veinModelDir <-"Vein/05.15.24_03.17PM"
compartmentModelDir <- "Compartment/04.19.24_05.39PM"

outputPDF <- FALSE

lossPlot <- function(modelDir, modelType){
    trainingLog <- read.csv(paste("SavedModels",modelDir,"TrainingLog.txt", sep="/"), sep="\t", header=TRUE)

    #first plot loss over Epochs, both InSample and OutSample
    lossData <- subset(trainingLog[c("Epoch","InSampleLoss","OutSampleLoss")])
    lossData <- lossData %>% pivot_longer(cols=c("InSampleLoss", "OutSampleLoss"), names_to="Sample",values_to="Loss" )

    plotTheme <-theme(axis.text=element_text(size=8),  axis.title = element_text(size=9),
    legend.text=element_text(size=5), 
    legend.title=element_blank(),
    legend.key.size = unit(3, 'mm'), legend.margin=margin(t=3,r=3,b=3,l=3))

    #epochStart of 0 means plot includes starting metrics (metrics before training)
    epochStart <- 0

    loss <- ggplot(subset(lossData, Epoch>=epochStart), aes(x=Epoch, y=Loss)) + geom_line(aes(color=Sample), linewidth=0.5)+
    scale_color_manual(values=c("red", "#41a2ec"), labels=c("Train","Test")) + plotTheme + 
    guides(color=guide_legend(position="inside")) + theme(legend.position.inside=c(0.7,0.8))

    ggsave(paste("PerformancePlots/loss_",modelType,".png",sep=""), units="cm", height=6, width=6)
    if(outputPDF){ggsave(paste("PerformancePlots/loss_",modelType,".pdf",sep=""), units="cm", height=6, width=6)}
}

dicePlots <-function(modelDir, modelType){
    trainingLog <- read.csv(paste("SavedModels",modelDir,"TrainingLog.txt", sep="/"), sep="\t", header=TRUE)
    diceData <- subset(trainingLog[c("Epoch","InSampleDiceCoeff","OutSampleDiceCoeff")])

    if(modelType=="vein"){
    inSampDice <- SplitToCol(diceData["InSampleDiceCoeff"], split=",", colnames=c("Not_Vein","Not_Leaf","Laterals","Intermediate","Small","Transverse","Fusion", "All_Class"))
    outSampDice <- SplitToCol(diceData["OutSampleDiceCoeff"], split=",", colnames=c("Not_Vein","Not_Leaf","Laterals","Intermediate","Small","Transverse","Fusion", "All_Class"))
    }
    else if (modelType=="compartment"){
    inSampDice <- SplitToCol(diceData["InSampleDiceCoeff"], split=",", colnames=c("Blade", "Auricle","Sheath","Background", "All_Class"))
    outSampDice <- SplitToCol(diceData["OutSampleDiceCoeff"], split=",", colnames=c("Blade", "Auricle","Sheath","Background", "All_Class"))
    }

    inSampDice["Epoch"] <- diceData["Epoch"]
    outSampDice["Epoch"] <- diceData["Epoch"]

    inSampDice[] <-lapply(inSampDice, gsub, pattern="\\[|\\]", replacement="")
    outSampDice[] <-lapply(outSampDice, gsub, pattern="\\[|\\]", replacement="")

    inVsOut <- diceData["Epoch"]
    inVsOut["InDice"] <- inSampDice["All_Class"]
    inVsOut["OutDice"] <- outSampDice["All_Class"]

    inSampDice <- inSampDice %>% select (-All_Class)
    outSampDice <- outSampDice %>% select (-All_Class)

    inVsOut <- transform(inVsOut, InDice = as.numeric(InDice),OutDice = as.numeric(OutDice))

    if(modelType=="vein"){
    inSampDice <- transform(inSampDice, Not_Vein  = as.numeric(Not_Vein),Not_Leaf  = as.numeric(Not_Leaf),
    Laterals = as.numeric(Laterals),Intermediate = as.numeric(Intermediate),Small=as.numeric(Small),Transverse=as.numeric(Transverse),
    Fusion = as.numeric(Fusion), Epoch=as.numeric(Epoch)  )

    outSampDice <- transform(outSampDice, Not_Vein  = as.numeric(Not_Vein),Not_Leaf  = as.numeric(Not_Leaf),
    Laterals = as.numeric(Laterals),Intermediate = as.numeric(Intermediate),Small=as.numeric(Small),Transverse=as.numeric(Transverse),
    Fusion = as.numeric(Fusion), Epoch=as.numeric(Epoch) )

    outSampDice <- outSampDice %>% pivot_longer(cols=c("Not_Vein","Not_Leaf","Laterals","Intermediate","Small","Transverse","Fusion"), names_to="Class",values_to="DiceScore" )
    inSampDice  <- inSampDice %>% pivot_longer(cols=c("Not_Vein","Not_Leaf","Laterals","Intermediate","Small","Transverse","Fusion"), names_to="Class",values_to="DiceScore" )

    }
    else if (modelType=="compartment"){
    inSampDice <- transform(inSampDice, Blade = as.numeric(Blade),Auricle  = as.numeric(Auricle),
    Sheath = as.numeric(Sheath),Background = as.numeric(Background),Epoch=as.numeric(Epoch))

    outSampDice <- transform(outSampDice, Blade = as.numeric(Blade),Auricle  = as.numeric(Auricle),
    Sheath = as.numeric(Sheath),Background = as.numeric(Background),Epoch=as.numeric(Epoch))

    outSampDice <- outSampDice %>% pivot_longer(cols=c("Blade", "Auricle","Sheath","Background"), names_to="Class",values_to="DiceScore" )
    inSampDice  <- inSampDice %>% pivot_longer(cols=c("Blade", "Auricle","Sheath","Background"), names_to="Class",values_to="DiceScore" )
    }

    inVsOut <- inVsOut %>% pivot_longer(cols=c("InDice", "OutDice"), names_to="Sample",values_to="DiceScore" )

    plotTheme <-theme(axis.text=element_text(size=8),  axis.title = element_text(size=9),
    legend.text=element_text(size=5), 
    legend.title=element_blank(),
    legend.key.size = unit(2, 'mm'), legend.margin=margin(t=1.5,r=3,b=1.5,l=3))

    epochStart <- 0

    colorScaleVals = c()
    breakVals = c()
    if(modelType=="vein"){
        colorScaleVals = c("#000000", '#FF8000','#FF00FF','#00FFFF','#00FF00','#0000FF','#FFFF00')
        breakVals = c("Not_Vein","Not_Leaf","Laterals","Intermediate","Small","Transverse","Fusion")
    }
    else if(modelType=="compartment"){
        colorScaleVals = c("#000000", '#646464','#C8C8C8','#FFFFFF')
        breakVals = c("Blade", "Auricle","Sheath","Background")
    }

    diceAllClass <- ggplot(subset(inVsOut, Epoch>=epochStart), aes(x=Epoch, y=DiceScore)) + geom_line(aes(color=Sample), linewidth=0.5)+
    scale_color_manual(values=c("red", "#41a2ec"), labels=c("Train","Test")) + plotTheme + 
    guides(color=guide_legend(position="inside")) + theme(legend.position.inside=c(0.7,0.3)) + ylim(0,1.0)

    ggsave(paste("PerformancePlots/dice_allClass_",modelType,".png",sep=""), units="cm", height=6, width=6)
    if(outputPDF){ggsave(paste("Performance/dice_allClass_",modelType,".pdf",sep=""), units="cm", height=6, width=6)}

    diceOutSamp <- ggplot(subset(outSampDice, Epoch>=epochStart), aes(x=Epoch, y=DiceScore)) + geom_line(aes(color=Class), linewidth=0.5)+
    scale_color_manual(values= colorScaleVals,
    breaks = breakVals) + plotTheme + 
    guides(color=guide_legend(position="inside",ncol=2)) + theme(legend.position.inside=c(0.6,0.16)) 

    ggsave(paste("PerformancePlots/dice_outSamp_",modelType,".png",sep=""), units="cm", height=6, width=6)
    if(outputPDF){ggsave(paste("PerformancePlots/dice_outSamp_",modelType,".pdf",sep=""), units="cm", height=6, width=6)}

    diceInSamp <- ggplot(subset(inSampDice, Epoch>=epochStart), aes(x=Epoch, y=DiceScore)) + geom_line(aes(color=Class), linewidth=0.5)+
    scale_color_manual(values= colorScaleVals,
    breaks = breakVals) + plotTheme + 
    guides(color=guide_legend(position="inside",ncol=2)) + theme(legend.position.inside=c(0.6,0.16))

    ggsave(paste("PerformancePlots/dice_inSamp_",modelType,".png",sep=""), units="cm", height=6, width=6)
    if(outputPDF){ggsave(paste("PerformancePlots/dice_inSamp_",modelType,".pdf",sep=""), units="cm", height=6, width=6)}
}

lossPlot(veinModelDir, "vein")
lossPlot(compartmentModelDir, "compartment")

dicePlots(veinModelDir, "vein")
dicePlots(compartmentModelDir, "compartment")