library(ggplot2)
library(dplyr)


pheno_data <- read.csv("phenotyping.csv")

pheno_data <- pheno_data %>% filter(Half != "c") #filters out leaf tips, marked with 'c'


outline <- "#848484"

theme_update(plot.title = element_text(hjust = 0.5),
panel.background = element_blank(), axis.text=element_text(size=26), axis.title=element_text(size=28), plot.margin=unit(c(1,2,1,1), 'cm')) 



#FusLeafAvg = aggregate(pheno_data$FusionPix.LeafPix_Img, list(pheno_data$Ear), FUN=mean)
#plot <- ggplot(FusLeafAvg, aes(x=x)) + geom_histogram(bins=9, fill = "yellow", color=outline) +
#labs(x="Avg. Fusion Pix/Leaf Pix: Image",y = "Genotype Count")
#ggsave("Figures/FusionOverLeafMeans_Img_Hist.pdf")

FusLeafAvg = aggregate(pheno_data$FusionPix.LeafPix_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(FusLeafAvg, aes(x=x)) + geom_histogram(bins=9, fill = "yellow", color=outline) +
labs(x="Avg. Fusion Pix/Leaf Pix: Blade",y = "Genotype Count")
ggsave("Figures/FusionOverLeafMeans_Blade_Hist.pdf")
ggsave("Figures/FusionOverLeafMeans_Blade_Hist.png")

#FusLeafAvg = aggregate(pheno_data$FusionPix.LeafPix_Sheath, list(pheno_data$Ear), FUN=mean)
#plot <- ggplot(FusLeafAvg, aes(x=x)) + geom_histogram(bins=9, fill = "yellow", color=outline) +
#labs(x="Avg. Fusion Pix/Leaf Pix: Sheath",y = "Genotype Count")
#ggsave("Figures/FusionOverLeafMeans_Sheath_Hist.pdf")



#Laterals
#LatLeafAvg = aggregate(pheno_data$LateralPix.LeafPix_Img, list(pheno_data$Ear), FUN=mean)
#plot <- ggplot(LatLeafAvg, aes(x = x)) + geom_histogram(bins=9, fill="magenta", color =outline)+
#labs(x="Avg. Lateral Pix/Leaf Pix: Image",y = "Genotype Count") 
#ggsave("Figures/LateralOverLeafMeans_Img_Hist.pdf")

LatLeafAvg = aggregate(pheno_data$LateralPix.LeafPix_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(LatLeafAvg, aes(x = x)) + geom_histogram(bins=9, fill="magenta", color =outline)+
labs(x="Avg. Lateral Pix/Leaf Pix: Blade",y = "Genotype Count") 
ggsave("Figures/LateralOverLeafMeans_Blade_Hist.pdf")
ggsave("Figures/LateralOverLeafMeans_Blade_Hist.png")

LatLeafAvg = aggregate(pheno_data$LateralPix.LeafPix_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(LatLeafAvg, aes(x = x)) + geom_histogram(bins=9, fill="magenta", color =outline)+
labs(x="Avg. Lateral Pix/Leaf Pix: Sheath",y = "Genotype Count") 
ggsave("Figures/LateralOverLeafMeans_Sheath_Hist.pdf")
ggsave("Figures/LateralOverLeafMeans_Sheath_Hist.png")

#Smalls
#SmallLeafAvg = aggregate(pheno_data$SmallPix.LeafPix_Img, list(pheno_data$Ear), FUN=mean)
#plot <- ggplot(SmallLeafAvg, aes(x = x)) + geom_histogram(bins = 9, fill="green", color=outline) +
#labs(x="Avg. Small Pix/Leaf Pix: Image",y = "Genotype Count")
#ggsave("Figures/SmallOverLeafMeans_Img_Hist.pdf")


SmallLeafAvg = aggregate(pheno_data$SmallPix.LeafPix_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(SmallLeafAvg, aes(x = x)) + geom_histogram(bins = 9, fill="green", color=outline) +
labs(x="Avg. Small Pix/Leaf Pix: Blade",y = "Genotype Count")
ggsave("Figures/SmallOverLeafMeans_Blade_Hist.pdf")
ggsave("Figures/SmallOverLeafMeans_Blade_Hist.png")

SmallLeafAvg = aggregate(pheno_data$SmallPix.LeafPix_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(SmallLeafAvg, aes(x = x)) + geom_histogram(bins = 9, fill="green", color=outline) +
labs(x="Avg. Small Pix/Leaf Pix: Sheath",y = "Genotype Count")
ggsave("Figures/SmallOverLeafMeans_Sheath_Hist.pdf")
ggsave("Figures/SmallOverLeafMeans_Sheath_Hist.png")



#General Vein Density

#VeinLeafAvg = aggregate(pheno_data$VeinPix.LeafPix_Img, list(pheno_data$Ear), FUN=mean)
#plot <- ggplot(VeinLeafAvg , aes(x=x)) + geom_histogram(bins = 9, fill="black", color=outline) + 
#labs(x="Avg. Vein Pix/Leaf Pix: Image",y = "Genotype Count")
#ggsave("Figures/VeinLeafAvgMeans_Img_Hist.pdf")

VeinLeafAvg = aggregate(pheno_data$VeinPix.LeafPix_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(VeinLeafAvg , aes(x=x)) + geom_histogram(bins = 9, fill="black", color=outline) + 
labs(x="Avg. Vein Pix/Leaf Pix: Blade",y = "Genotype Count")
ggsave("Figures/VeinLeafAvgMeans_Blade_Hist.pdf")
ggsave("Figures/VeinLeafAvgMeans_Blade_Hist.png")

VeinLeafAvg = aggregate(pheno_data$VeinPix.LeafPix_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(VeinLeafAvg , aes(x=x)) + geom_histogram(bins = 9, fill="black", color=outline) + 
labs(x="Avg. Vein Pix/Leaf Pix: Sheath",y = "Genotype Count")
ggsave("Figures/VeinLeafAvgMeans_Sheath_Hist.pdf")
ggsave("Figures/VeinLeafAvgMeans_Sheath_Hist.png")

#Intermediates
#IntermediateLeafAvg = aggregate(pheno_data$IntermediatePix.LeafPix_Img, list(pheno_data$Ear), FUN=mean)
#plot <- ggplot(IntermediateLeafAvg, aes(x=x)) + geom_histogram(bins = 9, fill="cyan", color=outline) +
#labs(x="Avg. Intermediate Pix/ Leaf Pix: Image",y = "Genotype Count")
#ggsave("Figures/IntermediateOverLeafMeans_Img_Hist.pdf")

IntermediateLeafAvg = aggregate(pheno_data$IntermediatePix.LeafPix_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(IntermediateLeafAvg, aes(x=x)) + geom_histogram(bins = 9, fill="cyan", color=outline) +
labs(x="Avg. Intermediate Pix/ Leaf Pix: Blade",y = "Genotype Count")
ggsave("Figures/IntermediateOverLeafMeans_Blade_Hist.pdf")
ggsave("Figures/IntermediateOverLeafMeans_Blade_Hist.png")

IntermediateLeafAvg = aggregate(pheno_data$IntermediatePix.LeafPix_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(IntermediateLeafAvg, aes(x=x)) + geom_histogram(bins = 9, fill="cyan", color=outline) +
labs(x="Avg. Intermediate Pix/ Leaf Pix: Sheath",y = "Genotype Count")
ggsave("Figures/IntermediateOverLeafMeans_Sheath_Hist.pdf")
ggsave("Figures/IntermediateOverLeafMeans_Sheath_Hist.png")

#Transverse
#TransverseLeafAvg = aggregate(pheno_data$TransversePix.LeafPix_Img, list(pheno_data$Ear), FUN=mean)
#plot <- ggplot(TransverseLeafAvg, aes(x=x)) + geom_histogram(bins = 9, fill="blue", color=outline) + 
#labs(x="Avg. Transverse Pix/Leaf Pix: Image",y = "Genotype Count")
#ggsave("Figures/TransverseOverLeafMeans_Img_Hist.pdf")

TransverseLeafAvg = aggregate(pheno_data$TransversePix.LeafPix_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(TransverseLeafAvg, aes(x=x)) + geom_histogram(bins = 9, fill="blue", color=outline) + 
labs(x="Avg. Transverse Pix/Leaf Pix: Blade",y = "Genotype Count")
ggsave("Figures/TransverseOverLeafMeans_Blade_Hist.pdf")
ggsave("Figures/TransverseOverLeafMeans_Blade_Hist.png")

TransverseLeafAvg = aggregate(pheno_data$TransversePix.LeafPix_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(TransverseLeafAvg, aes(x=x)) + geom_histogram(bins = 9, fill="blue", color=outline) + 
labs(x="Avg. Transverse Pix/Leaf Pix: Sheath",y = "Genotype Count")
ggsave("Figures/TransverseOverLeafMeans_Sheath_Hist.pdf")
ggsave("Figures/TransverseOverLeafMeans_Sheath_Hist.png")



pheno_data$Small_Intermediate_Combo_Blade <- pheno_data$SmallPix.LeafPix_Blade + pheno_data$IntermediatePix.LeafPix_Blade
pheno_data$Small_Intermediate_Combo_Sheath <- pheno_data$SmallPix.LeafPix_Sheath+ pheno_data$IntermediatePix.LeafPix_Sheath

Small_Intermediate_Combo_Blade_Avg = aggregate(pheno_data$Small_Intermediate_Combo_Blade, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(Small_Intermediate_Combo_Blade_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#00ffbf", color=outline) + 
labs(x="Avg. Small and Intermediate Combo: Blade",y = "Genotype Count")
ggsave("Figures/Small_InterCombo_Blade_Hist.pdf")
ggsave("Figures/Small_InterCombo_Blade_Hist.png")


Small_Intermediate_Combo_Sheath_Avg = aggregate(pheno_data$Small_Intermediate_Combo_Sheath, list(pheno_data$Ear), FUN=mean)
plot <- ggplot(Small_Intermediate_Combo_Sheath_Avg, aes(x=x)) + geom_histogram(bins = 9, fill="#00ffbf", color=outline) + 
labs(x="Avg. Small and Intermediate Combo: Sheath",y = "Genotype Count")
ggsave("Figures/Small_InterCombo_Sheath_Hist.pdf")
ggsave("Figures/Small_InterCombo_Sheath_Hist.png")



traits = vars(VeinPix.LeafPix_Blade,VeinPix.LeafPix_Sheath,FusionPix.LeafPix_Blade,LateralPix.LeafPix_Blade,
            LateralPix.LeafPix_Sheath,IntermediatePix.LeafPix_Blade, IntermediatePix.LeafPix_Sheath,
            SmallPix.LeafPix_Blade, SmallPix.LeafPix_Sheath, TransversePix.LeafPix_Blade,
            TransversePix.LeafPix_Sheath, Small_Intermediate_Combo_Blade, Small_Intermediate_Combo_Sheath)


accession_means <- pheno_data %>%
    group_by(WiDivName) %>%
    dplyr::summarize_at(.vars = traits, .funs = mean, na.rm=TRUE) %>% filter(WiDivName!="")


logFusion_Blade <- log10(accession_means$FusionPix.LeafPix_Blade)
#logFusion_Sheath <- log10(accession_means$FusionPix.LeafPix_Sheath)

#logVeins <- log10(accession_means$VeinPix.LeafPix_Img)

accession_means["LogFusion_Blade"] <- logFusion_Blade
#accession_means["LogFusion_Sheath"] <- logFusion_Sheath
#accession_means["LogVeins"] <- logVeins


logSmall_Sheath <- log10(accession_means$SmallPix.LeafPix_Sheath)
accession_means["LogSmall_Sheath"] <- logSmall_Sheath


plot <- ggplot(accession_means, aes(x=LogFusion_Blade)) + geom_histogram(bins = 9, fill="yellow", color=outline) + 
labs(x="Log Transformed \nAvg. Fusion Pix/Leaf Pix: Blade",y = "Genotype Count")
ggsave("Figures/LogFusion_Blade_Hist.pdf")
ggsave("Figures/LogFusion_Blade_Hist.png")


plot <- ggplot(accession_means, aes(x=LogSmall_Sheath)) + geom_histogram(bins = 9, fill="green", color=outline) + 
labs(x="Log Transformed \nAvg. Small Pix/Leaf Pix: Sheath",y = "Genotype Count")
ggsave("Figures/LogSmall_Sheath_Hist.pdf")
ggsave("Figures/LogSmall_Sheath_Hist.png")

#plot <- ggplot(accession_means, aes(x=LogFusion_Sheath)) + geom_histogram(bins = 9, fill="yellow", color=outline) + 
#labs(x="Log Transformed \nAvg. Fusion Pix/Leaf Pix: Sheath",y = "Genotype Count")
#ggsave("Figures/LogFusion_Sheath_Hist.pdf")

#plot <- ggplot(accession_means, aes(x=LogVeins)) + geom_histogram(bins = 9, fill="black", color=outline)
#ggsave("Figures/LogVeinsHist.pdf")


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
colnames(accession_means)[which(names(accession_means) == "IntermediatePix.LeafPix_Sheath")] <- "Intermediate_Sheath"
colnames(accession_means)[which(names(accession_means) == "SmallPix.LeafPix_Blade")] <- "Small_Blade"
colnames(accession_means)[which(names(accession_means) == "SmallPix.LeafPix_Sheath")] <- "Small_Sheath"
colnames(accession_means)[which(names(accession_means) == "TransversePix.LeafPix_Blade")] <- "Transverse_Blade"
colnames(accession_means)[which(names(accession_means) == "TransversePix.LeafPix_Sheath")] <- "Transverse_Sheath"
colnames(accession_means)[which(names(accession_means) == "Small_Intermediate_Combo_Blade")] <- "Small.Inter.Combo_Blade"
colnames(accession_means)[which(names(accession_means) == "Small_Intermediate_Combo_Sheath")] <- "Small.Inter.Combo_Sheath"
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
