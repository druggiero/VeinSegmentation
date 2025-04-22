library(ggplot2)
library(dplyr)
library(confintr)


pheno_data <- read.csv("phenotypingData.csv")
print(colnames(pheno_data))


pheno_data <- pheno_data %>% filter(Half != "c") #filters out leaf tips, marked with 'c'
pheno_data$SmallPixDensity_Sheath <- pheno_data$SmallPixDensity_Sheath + 0.0000001    #adding small number to elimate INF vals when log

outline <- "#848484"

theme_update(plot.title = element_text(hjust = 0.5),
panel.background = element_blank(), axis.text=element_text(size=26), axis.title=element_text(size=28), plot.margin=unit(c(1,2,1,1), 'cm')) 

pdf<-FALSE

#Fusions
FusLeafAvg = aggregate(pheno_data$FusionPixDensity_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(FusLeafAvg, aes(x=x)) + geom_histogram(bins=9, fill = "yellow", color=outline) +
labs(x="Fusion Pixel Density: Blade",y = "Genotype Count")
ggsave("Figures/FusionPixDensity_Blade_Hist.png")
if(pdf){ggsave("Figures/FusionPixDensity_Blade_Hist.pdf")}


#Laterals
LatLeafAvg = aggregate(pheno_data$LateralPixDensity_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(LatLeafAvg, aes(x = x)) + geom_histogram(bins=9, fill="magenta", color =outline)+
labs(x="Lateral Pixel Density: Blade",y = "Genotype Count") 
ggsave("Figures/LateralPixDensity_Blade_Hist.png")
if(pdf){ggsave("Figures/LateralPixDensity_Blade_Hist.pdf")}

LatLeafAvg = aggregate(pheno_data$LateralPixDensity_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(LatLeafAvg, aes(x = x)) + geom_histogram(bins=9, fill="magenta", color =outline)+
labs(x="Lateral Pixel Density: Sheath",y = "Genotype Count") 
ggsave("Figures/LateralPixDensity_Sheath_Hist.png")
if(pdf){ggsave("Figures/LateralPixDensity_Sheath_Hist.pdf")}

#Smalls
SmallLeafAvg = aggregate(pheno_data$SmallPixDensity_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(SmallLeafAvg, aes(x = x)) + geom_histogram(bins = 9, fill="green", color=outline) +
labs(x="Small Pixel Density: Blade",y = "Genotype Count")
ggsave("Figures/SmallPixDensity_Blade_Hist.png")
if(pdf){ggsave("Figures/SmallPixDensity_Blade_Hist.pdf")}

SmallLeafAvg = aggregate(pheno_data$SmallPixDensity_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(SmallLeafAvg, aes(x = x)) + geom_histogram(bins = 9, fill="green", color=outline) +
labs(x="Small Pixel Density: Sheath",y = "Genotype Count")
ggsave("Figures/SmallPixDensity_Sheath_Hist.png")
if(pdf){ggsave("Figures/SmallPixDensity_Sheath_Hist.pdf")}

#General Vein Density
VeinLeafAvg = aggregate(pheno_data$VeinPixDensity_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(VeinLeafAvg , aes(x=x)) + geom_histogram(bins = 9, fill="black", color=outline) + 
labs(x="General Vein Pixel Density: Blade",y = "Genotype Count")
ggsave("Figures/VeinPixDensity_Blade_Hist.png")
if(pdf){ggsave("Figures/VeinPixDensity_Blade_Hist.pdf")}

VeinLeafAvg = aggregate(pheno_data$VeinPixDensity_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(VeinLeafAvg , aes(x=x)) + geom_histogram(bins = 9, fill="black", color=outline) + 
labs(x="General Vein Pixel Density: Sheath",y = "Genotype Count")
ggsave("Figures/VeinPixDensity_Sheath_Hist.png")
if(pdf){ggsave("Figures/VeinPixDensity_Sheath_Hist.pdf")}

#Intermediates
IntermediateLeafAvg = aggregate(pheno_data$IntermediatePixDensity_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(IntermediateLeafAvg, aes(x=x)) + geom_histogram(bins = 9, fill="cyan", color=outline) +
labs(x="Intermediate Pixel Density: Blade",y = "Genotype Count")
ggsave("Figures/IntermediatePixDensity_Blade_Hist.png")
if(pdf){ggsave("Figures/IntermediatePixDensity_Blade_Hist.pdf")}

#Transverse
TransverseLeafAvg = aggregate(pheno_data$TransversePixDensity_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(TransverseLeafAvg, aes(x=x)) + geom_histogram(bins = 9, fill="blue", color=outline) + 
labs(x="Transverse Pixel Density: Blade",y = "Genotype Count")
ggsave("Figures/TransversePixDensity_Blade_Hist.png")
if(pdf){ggsave("Figures/TransversePixDensity_Blade_Hist.pdf")}

TransverseLeafAvg = aggregate(pheno_data$TransversePixDensity_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(TransverseLeafAvg, aes(x=x)) + geom_histogram(bins = 9, fill="blue", color=outline) + 
labs(x="Transverse Pixel Density: Sheath",y = "Genotype Count")
ggsave("Figures/TransversePixDensity_Sheath_Hist.png")
if(pdf){ggsave("Figures/TransversePixDensity_Sheath_Hist.pdf")}


#Transverse Counts
TransverseLeafCountsAvg = aggregate(pheno_data$Transverse_cm2_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(TransverseLeafCountsAvg, aes(x=x)) + geom_histogram(bins = 9, fill="blue", color=outline) + 
labs(x="Transverse Veins Per cm2: Blade",y = "Genotype Count")
ggsave("Figures/Transverse_cm2_Blade_Hist.png")
if(pdf){ggsave("Figures/Transverse_cm2_Blade_Hist.pdf")}

TransverseLeafCountsAvg = aggregate(pheno_data$Transverse_cm2_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(TransverseLeafCountsAvg, aes(x=x)) + geom_histogram(bins = 9, fill="blue", color=outline) + 
labs(x="Transverse Veins Per cm2: Sheath",y = "Genotype Count")
ggsave("Figures/Transverse_cm2_Sheath_Hist.png")
if(pdf){ggsave("Figures/Transverse_cm2_Sheath_Hist.pdf")}



#Small + Intermediate Pixel Density
Small_Intermediate_Combo_Blade_Avg = aggregate(pheno_data$SmallInterPixDensity_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(Small_Intermediate_Combo_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#00ffbf", color=outline) + 
labs(x="Small & Intermediate Pixel Density: Blade",y = "Genotype Count")
ggsave("Figures/SmallInterPixDensity_Blade_Hist.png")
if(pdf){ggsave("Figures/SmallInterPixDensity_Blade_Hist.pdf")}

Small_Intermediate_Combo_Sheath_Avg = aggregate(pheno_data$SmallInterPixDensity_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(Small_Intermediate_Combo_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#00ffbf", color=outline) + 
labs(x="Small & Intermediate Pixel Density: Sheath",y = "Genotype Count")
ggsave("Figures/SmallInterPixDensity_Sheath_Hist.png")
if(pdf){ggsave("Figures/SmallInterPixDensity_Sheath_Hist.pdf")}

#Long Vein Pixel Density
LongVeins_Blade_Avg = aggregate(pheno_data$LongVeinPixDensity_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(LongVeins_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#9a4eff", color=outline) + 
labs(x="Long Veins Pixel Density: Blade",y = "Genotype Count")
ggsave("Figures/LongVeinPixDensity_Blade_Hist.png")
if(pdf){ggsave("Figures/LongVeinPixDensity_Blade_Hist.pdf")}

LongVeins_Sheath_Avg = aggregate(pheno_data$LongVeinPixDensity_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(LongVeins_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#9a4eff", color=outline) + 
labs(x="Long Veins Pixel Density: Sheath",y = "Genotype Count")
ggsave("Figures/LongVeinPixDensity_Sheath_Hist.png")
if(pdf){ggsave("Figures/LongVeinPixDensity_Sheath_Hist.pdf")}


#Long Veins Counts
LongVeins_Count_Blade_Avg = aggregate(pheno_data$LongVeins_cm_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(LongVeins_Count_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#9a4eff", color=outline) + 
labs(x="Long Veins Per cm: Blade",y = "Genotype Count")
ggsave("Figures/LongVeins_cm_Blade_Hist.png")
if(pdf){ggsave("Figures/LongVeins_cm_Blade_Hist.pdf")}


LongVeins_Count_Sheath_Avg = aggregate(pheno_data$LongVeins_cm_Sheath, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(LongVeins_Count_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#9a4eff", color=outline) + 
labs(x="Long Veins Per cm: Sheath",y = "Genotype Count")
ggsave("Figures/LongVeins_cm_Sheath_Hist.png")
if(pdf){ggsave("Figures/LongVeins_cm_Sheath_Hist.pdf")}


#IVD_CenterCenter
IVD_CenterCenter_Blade_Avg = aggregate(pheno_data$IVD_mm_CenterCenter_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(IVD_CenterCenter_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#430404", color=outline) + 
labs(x="IVDcc (mm): Blade",y = "Genotype Count")
ggsave("Figures/IVD_CenterCenter_Blade_Hist.png")
if(pdf){ggsave("Figures/IVD_CenterCenter_Blade_Hist.pdf")}

IVD_CenterCenter_Sheath_Avg = aggregate(pheno_data$IVD_mm_CenterCenter_Sheath, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(IVD_CenterCenter_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#430404", color=outline) + 
labs(x="IVDcc (mm): Sheath",y = "Genotype Count")
ggsave("Figures/IVD_CenterCenter_Sheath_Hist.png")
if(pdf){ggsave("Figures/IVD_CenterCenter_Sheath_Hist.pdf")}

IVD_CenterCenter_StdDev_Blade_Avg = aggregate(pheno_data$IVD_mm_CenterCenter_StdDev_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(IVD_CenterCenter_StdDev_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#430404", color=outline) + 
labs(x="IVDcc (mm) Std Dev: Blade",y = "Genotype Count")
ggsave("Figures/IVD_CenterCenter_StdDev_Blade_Hist.png")
if(pdf){ggsave("Figures/IVD_CenterCenter_StdDev_Blade_Hist.pdf")}

IVD_CenterCenter_StdDev_Sheath_Avg = aggregate(pheno_data$IVD_mm_CenterCenter_StdDev_Sheath, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(IVD_CenterCenter_StdDev_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#430404", color=outline) + 
labs(x="IVDcc (mm) Std Dev: Sheath",y = "Genotype Count")
ggsave("Figures/IVD_CenterCenter_StdDev_Sheath_Hist.png")
if(pdf){ggsave("Figures/IVD_CenterCenter_StdDev_Sheath_Hist.pdf")}

#IVD_EdgeEdge
IVD_EdgeEdge_Blade_Avg = aggregate(pheno_data$IVD_mm_EdgeEdge_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(IVD_EdgeEdge_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#5d0505", color=outline) + 
labs(x="IVDee (mm): Blade",y = "Genotype Count")
ggsave("Figures/IVD_EdgeEdge_Blade_Hist.png")
if(pdf){ggsave("Figures/IVD_EdgeEdge_Blade_Hist.pdf")}

IVD_EdgeEdge_Sheath_Avg = aggregate(pheno_data$IVD_mm_EdgeEdge_Sheath, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(IVD_EdgeEdge_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#5d0505", color=outline) + 
labs(x="IVDee (mm): Sheath",y = "Genotype Count")
ggsave("Figures/IVD_EdgeEdge_Sheath_Hist.png")
if(pdf){ggsave("Figures/IVD_EdgeEdge_Sheath_Hist.pdf")}

IVD_EdgeEdge_StdDev_Blade_Avg = aggregate(pheno_data$IVD_mm_EdgeEdge_StdDev_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(IVD_EdgeEdge_StdDev_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#5d0505", color=outline) + 
labs(x="IVDee (mm) Std Dev: Blade",y = "Genotype Count")
ggsave("Figures/IVD_EdgeEdge_StdDev_Blade_Hist.png")
if(pdf){ggsave("Figures/IVD_EdgeEdge_StdDev_Blade_Hist.pdf")}

IVD_EdgeEdge_StdDev_Sheath_Avg = aggregate(pheno_data$IVD_mm_EdgeEdge_StdDev_Sheath, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(IVD_EdgeEdge_StdDev_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#5d0505", color=outline) + 
labs(x="IVDee (mm) Std Dev: Sheath",y = "Genotype Count")
ggsave("Figures/IVD_EdgeEdge_StdDev_Sheath_Hist.png")
if(pdf){ggsave("Figures/IVD_EdgeEdge_StdDev_Sheath_Hist.pdf")}


#Lateral IVDee
Lateral_IVD_EdgeEdge_Blade_Avg = aggregate(pheno_data$Lateral_IVD_mm_EdgeEdge_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(Lateral_IVD_EdgeEdge_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#89608f", color=outline) + 
labs(x="Lateral IVDee (mm): Blade",y = "Genotype Count")
ggsave("Figures/Lateral_IVD_mm_EdgeEdge_Blade_Hist.png")
if(pdf){ggsave("Figures/Lateral_IVD_mm_EdgeEdge_Blade_Hist.pdf")}

Lateral_IVD_EdgeEdge_Sheath_Avg = aggregate(pheno_data$Lateral_IVD_mm_EdgeEdge_Sheath, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(Lateral_IVD_EdgeEdge_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#89608f", color=outline) + 
labs(x="Lateral IVDee (mm): Sheath",y = "Genotype Count")
ggsave("Figures/Lateral_IVD_mm_EdgeEdge_Sheath_Hist.png")
if(pdf){ggsave("Figures/Lateral_IVD_mm_EdgeEdge_Sheath_Hist.pdf")}

#SmallInter IVDcc
SmallInter_IVD_CenterCenter_Blade_Avg = aggregate(pheno_data$SmallInter_IVD_mm_CenterCenter_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(SmallInter_IVD_CenterCenter_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#7cb5a7", color=outline) + 
labs(x="Small & Intermediate IVDcc (mm): Blade",y = "Genotype Count")
ggsave("Figures/SmallInter_IVD_mm_CenterCenter_Blade_Hist.png")
if(pdf){ggsave("Figures/SmallInter_IVD_mm_CenterCenter_Blade_Hist.pdf")}


#InterPerLateralPair
InterPerLateralPair_Blade_Avg = aggregate(pheno_data$InterPerLateralPair_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(InterPerLateralPair_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#00ddd2", color=outline) + 
labs(x="Intermediates per Lateral Pair: Blade",y = "Genotype Count")
ggsave("Figures/InterPerLateralPair_Blade_Hist.png")
if(pdf){ggsave("Figures/InterPerLateralPair_Blade_Hist.pdf")}


#SmallInterPerLateralPair
SmallInterPerLateralPair_Blade_Avg = aggregate(pheno_data$SmallInterPerLateralPair_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(SmallInterPerLateralPair_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#36d0b1", color=outline) + 
labs(x="Small & Intermediates per Lateral Pair: Blade",y = "Genotype Count")
ggsave("Figures/SmallInterPerLateralPair_Blade_Hist.png")
if(pdf){ggsave("Figures/SmallInterPerLateralPair_Blade_Hist.pdf")}

SmallInterPerLateralPair_Sheath_Avg = aggregate(pheno_data$SmallInterPerLateralPair_Sheath, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(SmallInterPerLateralPair_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#36d0b1", color=outline) + 
labs(x="Small & Intermediates per Lateral Pair: Sheath",y = "Genotype Count")
ggsave("Figures/SmallInterPerLateralPair_Sheath_Hist.png")
if(pdf){ggsave("Figures/SmallInterPerLateralPair_Sheath_Hist.pdf")}



#Vein Width - General
VeinWidth_Blade_Avg = aggregate(pheno_data$VeinWidth_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(VeinWidth_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#10032b", color=outline) + 
labs(x="Vein Width: Blade",y = "Genotype Count")
ggsave("Figures/VeinWidth_Blade_Hist.png")
if(pdf){ggsave("Figures/VeinWidth_Blade_Hist.pdf")}

VeinWidth_Sheath_Avg = aggregate(pheno_data$VeinWidth_Sheath, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(VeinWidth_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#10032b", color=outline) + 
labs(x="Vein Width: Sheath",y = "Genotype Count")
ggsave("Figures/VeinWidth_Sheath_Hist.png")
if(pdf){ggsave("Figures/VeinWidth_Sheath_Hist.pdf")}

#Vein Width - Lateral
VeinWidthLateral_Blade_Avg = aggregate(pheno_data$LateralWidth_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(VeinWidthLateral_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#a40097", color=outline) + 
labs(x="Lateral Width: Blade",y = "Genotype Count")
ggsave("Figures/LateralWidth_Blade_Hist.png")
if(pdf){ggsave("Figures/LateralWidth_Blade_Hist.pdf")}

VeinWidthLateral_Sheath_Avg = aggregate(pheno_data$LateralWidth_Sheath, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(VeinWidthLateral_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#a40097", color=outline) + 
labs(x="Lateral Width: Sheath",y = "Genotype Count")
ggsave("Figures/LateralWidth_Sheath_Hist.png")
if(pdf){ggsave("Figures/LateralWidth_Sheath_Hist.pdf")}

#Vein Width - Small + Intermediate
VeinWidthSmallInter_Blade_Avg = aggregate(pheno_data$SmallInterWidth_Blade, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(VeinWidthSmallInter_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#018f73", color=outline) + 
labs(x="Small & Inter Width: Blade",y = "Genotype Count")
ggsave("Figures/SmallInterWidth_Blade_Hist.png")
if(pdf){ggsave("Figures/SmallInterWidth_Blade_Hist.pdf")}

VeinWidthSmallInter_Sheath_Avg = aggregate(pheno_data$SmallInterWidth_Sheath, list(pheno_data$Ear), FUN=mean, na.rm=TRUE)
plot <- ggplot(VeinWidthSmallInter_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#018f73", color=outline) + 
labs(x="Small & Inter Width: Sheath",y = "Genotype Count")
ggsave("Figures/SmallInterWidth_Sheath_Hist.png")
if(pdf){ggsave("Figures/SmallInterWidth_Sheath_Hist.pdf")}


traits = vars(VeinPixDensity_Blade,VeinPixDensity_Sheath,
            FusionPixDensity_Blade,
            LateralPixDensity_Blade, LateralPixDensity_Sheath,
            IntermediatePixDensity_Blade, 
            SmallPixDensity_Blade, 
            TransversePixDensity_Blade,TransversePixDensity_Sheath,
            Transverse_cm2_Blade, Transverse_cm2_Sheath, 
            SmallInterPixDensity_Blade, SmallInterPixDensity_Sheath, 
            LongVeinPixDensity_Blade, LongVeinPixDensity_Sheath,
            LongVeins_cm_Blade, LongVeins_cm_Sheath,
            IVD_mm_CenterCenter_Blade, IVD_mm_CenterCenter_Sheath,
            IVD_mm_CenterCenter_StdDev_Blade, IVD_mm_CenterCenter_StdDev_Sheath,
            IVD_mm_EdgeEdge_Blade, IVD_mm_EdgeEdge_Sheath,
            IVD_mm_EdgeEdge_StdDev_Blade, IVD_mm_EdgeEdge_StdDev_Sheath,
            Lateral_IVD_mm_EdgeEdge_Blade, Lateral_IVD_mm_EdgeEdge_Sheath,
            SmallInter_IVD_mm_CenterCenter_Blade,
            InterPerLateralPair_Blade,
            SmallInterPerLateralPair_Blade,SmallInterPerLateralPair_Sheath,
            VeinWidth_Blade, VeinWidth_Sheath,
            LateralWidth_Blade, LateralWidth_Sheath,
            SmallInterWidth_Blade, SmallInterWidth_Sheath)

accession_means <- pheno_data %>%
    group_by(WiDivName) %>%
    dplyr::summarize_at(.vars = traits, .funs = mean, na.rm=TRUE) %>% filter(WiDivName!="")

#Log Fusion
logFusion_Blade <- log10(accession_means$FusionPixDensity_Blade)

accession_means["LogFusion_Blade"] <- logFusion_Blade

plot <- ggplot(accession_means, aes(x=LogFusion_Blade)) + geom_histogram(bins = 9, fill="yellow", color=outline) + 
labs(x="Log Transformed \nAvg. Fusion Pix/Leaf Pix: Blade",y = "Genotype Count")
ggsave("Figures/LogFusion_Blade_Hist.png")
if(pdf){ggsave("Figures/LogFusion_Blade_Hist.pdf")}



print(colnames(accession_means))

#make names match SNP set
accession_means['WiDivName'][accession_means['WiDivName'] == 'Yu796_NS'] <- 'YU796NS'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKFBLL'] <- 'FBLL'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKFBLA'] <- 'FBLA'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK6F629'] <- '6F629'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK6M502A'] <- '6M502A'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK29MIBZ2'] <- '29MIBZ2'
accession_means['WiDivName'][accession_means['WiDivName'] == 'Mo18W'] <- 'MO18W'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKF118'] <- 'F118'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKLIBC_4'] <- 'LIBC_4'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKMBWZ'] <- 'MBWZ'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKAQA3'] <- 'AQA3'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK91IFC2'] <- '91IFC2'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK2FADB'] <- '2FADB'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKMM501D'] <- 'MM501D'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK3IJI1'] <- '3IJI1'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK2MCDB'] <- '2MCDB'
accession_means['WiDivName'][accession_means['WiDivName'] == 'NKNP899'] <- 'NP899'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKMDF-13D'] <- 'DKMFD-13D'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKMBPM'] <- 'MBPM'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKIBB15'] <- 'IBB15'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKIBC2'] <- 'IBC2'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK2MA22'] <- '2MA22'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK6M502'] <- '6M502'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK78551S'] <- '78551S'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK87916W'] <- '87916W'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKHB8229'] <- 'HB8229'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKIBB14'] <- 'IBB14'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DKMBST']  <- 'MBST'
accession_means['WiDivName'][accession_means['WiDivName'] == 'DK2FACC'] <- '2FACC'
accession_means['WiDivName'][accession_means['WiDivName'] == 'NK792'] <- '792'
accession_means['WiDivName'][accession_means['WiDivName'] == 'CI_31A'] <- 'CI31A'
accession_means['WiDivName'][accession_means['WiDivName'] == 'CI_90C'] <- 'CI90C'


colnames(accession_means)[which(names(accession_means) == "VeinPix.LeafPix_Blade")] <- "Vein_Blade"
colnames(accession_means)[which(names(accession_means) == "VeinPix.LeafPix_Sheath")] <- "Vein_Sheath"
colnames(accession_means)[which(names(accession_means) == "FusionPix.LeafPix_Blade")] <- "Fusion_Blade"
colnames(accession_means)[which(names(accession_means) == "LateralPix.LeafPix_Blade")] <- "Lateral_Blade"
colnames(accession_means)[which(names(accession_means) == "LateralPix.LeafPix_Sheath")] <- "Lateral_Sheath"
colnames(accession_means)[which(names(accession_means) == "IntermediatePix.LeafPix_Blade")] <- "Intermediate_Blade"
colnames(accession_means)[which(names(accession_means) == "SmallPix.LeafPix_Blade")] <- "Small_Blade"
colnames(accession_means)[which(names(accession_means) == "SmallPix.LeafPix_Sheath")] <- "Small_Sheath"
colnames(accession_means)[which(names(accession_means) == "TransversePix.LeafPix_Blade")] <- "Transverse_Blade"
colnames(accession_means)[which(names(accession_means) == "TransversePix.LeafPix_Sheath")] <- "Transverse_Sheath"
colnames(accession_means)[which(names(accession_means) == "Small_Intermediate_Combo_Blade")] <- "Small.Inter.Combo_Blade"
colnames(accession_means)[which(names(accession_means) == "Small_Intermediate_Combo_Sheath")] <- "Small.Inter.Combo_Sheath"
colnames(accession_means)[which(names(accession_means) == "LongVeins_Blade")] <- "LongVeins_Blade"
colnames(accession_means)[which(names(accession_means) == "LongVeins_Sheath")] <- "LongVeins_Sheath"
colnames(accession_means)[which(names(accession_means) == "LogFusion_Blade")] <- "Fusion.Log_Blade"
colnames(accession_means)[which(names(accession_means) == "LogSmall_Sheath")] <- "Small.Log_Sheath"


#drop rows with lines missing from SNP set
accession_means_GWAS <- subset(accession_means, !(WiDivName %in% c("W59E","CL18","CL22",
                                                                    "WD456","CML_451", "HP72-11",
                                                                    "ND101", "PHT69", "DK84QAB1",
                                                                    "LH143_CMS", "PHM49", "CML_144",
                                                                    "CML_176", "CML_376", "B73Htrhm",
                                                                    "WD", "W7151", "CI_82B", "CML103")))


write.table(accession_means_GWAS, "GWAS/accession_means_GWAS.txt", quote=FALSE,  sep = '\t', row.names = FALSE)

#make names match Correlation Dataset
accession_means['WiDivName'][accession_means['WiDivName'] == 'YU796NS'] <- 'Yu796_NS'
accession_means['WiDivName'][accession_means['WiDivName'] == 'MO18W'] <- 'Mo18W' 

write.table(accession_means, "GWAS/accession_means_Correlation.txt", quote=FALSE,  sep = '\t', row.names = FALSE)
write.table(accession_means, "CorrelationAnalysis/accession_means_Correlation.txt", quote=FALSE,  sep = '\t', row.names = FALSE)

#print(ci_mean(accession_means$Vein_Blade)$estimate) #mean
#print(ci_mean(accession_means$Lateral_Blade)$interval)

traits <- c("VeinPixDensity_Blade", "VeinPixDensity_Sheath", "FusionPixDensity_Blade","LateralPixDensity_Blade",
"LateralPixDensity_Sheath", "IntermediatePixDensity_Blade", "SmallPixDensity_Blade",
"TransversePixDensity_Blade", "TransversePixDensity_Sheath", "Transverse_cm2_Blade", "Transverse_cm2_Sheath", "SmallInterPixDensity_Blade",
"SmallInterPixDensity_Sheath" , "LongVeinPixDensity_Blade", "LongVeinPixDensity_Sheath", "LongVeins_cm_Blade" ,"LongVeins_cm_Sheath",
"IVD_mm_CenterCenter_Blade", "IVD_mm_CenterCenter_Sheath", "IVD_mm_CenterCenter_StdDev_Blade", "IVD_mm_CenterCenter_StdDev_Sheath", "IVD_mm_EdgeEdge_Blade", "IVD_mm_EdgeEdge_Sheath",
"IVD_mm_EdgeEdge_StdDev_Blade", "IVD_mm_EdgeEdge_StdDev_Sheath", "Lateral_IVD_mm_EdgeEdge_Blade", "Lateral_IVD_mm_EdgeEdge_Sheath", "SmallInter_IVD_mm_CenterCenter_Blade",
"InterPerLateralPair_Blade", "SmallInterPerLateralPair_Blade", "SmallInterPerLateralPair_Sheath", "VeinWidth_Blade" , "VeinWidth_Sheath" ,"LateralWidth_Blade", "LateralWidth_Sheath",
"SmallInterWidth_Blade", "SmallInterWidth_Sheath", "LogFusion_Blade", "LongVeins_cm_To_FusionFreq_Blade")


means <- lapply(accession_means[,-1], function(x) {ci_mean(x)$estimate} )
ci_2.5 <- lapply(accession_means[,-1], function(x) {ci_mean(x)$interval[1]})
ci_97.5 <- lapply(accession_means[,-1], function(x) {ci_mean(x)$interval[2]})

lists = list(trait=traits, mean=means,ci_2.5 = ci_2.5, ci_97.5 = ci_97.5)

mean_CI <- as.data.frame(do.call(cbind, lists))
mean_CI <- apply(mean_CI,2,as.character)
#print(mean_CI)

write.csv(mean_CI, "means_CI.csv", row.names=FALSE)