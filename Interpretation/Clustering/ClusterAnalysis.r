library(ggplot2)
library(tidyr)
library(ggsignif)
library(multcompView)
library(dplyr)

clusterData <- read.csv("Vein/clusters.csv")
print(head(clusterData))
clusterData$Cluster <-factor(clusterData$Cluster, levels=c('1','0'))
ggplot(clusterData, aes(fill=Cluster, x=Layer)) + geom_bar(position="fill") + coord_flip()+   scale_x_reverse()+ guides(fill=guide_legend(reverse=TRUE))+
scale_fill_manual(values = c("#5E4FA2","#9E0142" )) +
#geom_text(aes(label = after_stat(scales::percent(ave(count, x, FUN = function(x) x / sum(x))))), stat="count", size = 3, hjust = 1.4, vjust = 1.2, position = "fill", color="White") +
theme(panel.background = element_blank()) + ylab("Percentage")
ggsave("Vein/clusterAnalysis_vein.pdf", height=4, width=4)


clusterData$Cluster <-factor(clusterData$Cluster, levels=c('0','1'))
clusterData <- pivot_longer(clusterData, cols=ends_with("_score"), names_to="Probe",values_to="MeanActivation")

#vio <- ggplot(clusterData[clusterData$Probe %in% c("P1_score","P2_score","P3_score","P4_score","P5_score"),], aes(Cluster, MeanActivation)) +geom_boxplot(aes(fill=Probe)) 
#ggsave("vein_ProbesReal.png")


pvals = c()
for (probe in c("P1_score","P2_score","P3_score","P4_score","P5_score")){
    c0 <- subset(clusterData, Cluster == 0 & Probe == probe)[,'MeanActivation']
    c1 <- subset(clusterData, Cluster == 1 & Probe == probe)[,'MeanActivation']

    #print(probe)
    #print(lapply(c0, mean, na.rm = TRUE))
    #print(lapply(c1, mean, na.rm = TRUE))

    t_test <- t.test(c0,c1)
    #print(t_test)
   
    pvals <- c(pvals, t_test$p.value)
}
print(pvals)

dat_text <- data.frame(
    label = pvals,
    Probe = c("P1_score","P2_score","P3_score","P4_score","P5_score")
)
stripLabels <- as_labeller(c("P1_score" = "P1","P2_score" = "P2","P3_score" = "P3" ,"P4_score" = "P4" ,"P5_score" = "P5"))
vio <- ggplot(clusterData[clusterData$Probe %in% c("P1_score","P2_score","P3_score","P4_score","P5_score"),], aes(Cluster, MeanActivation)) +
geom_boxplot(aes(fill=Cluster)) + scale_fill_manual(values=c("#9E0142","#5E4FA2"))+
#stat_summary(fun.y="mean", col="green") + 
facet_wrap(~Probe, scales="free", labeller = stripLabels) +
geom_signif(comparisons = list(c("0","1")), test=t.test, map_signif_level = TRUE, vjust = 0.2, textsize=4, tip_length = 0.02) + 
theme(strip.text=element_text(size=12, margin=margin(1.5,0,2.5,0), face="bold"), axis.text = element_text(size=12), legend.position="none")
#vio <- ggplot(clusterData[clusterData$Probe %in% c("P1_score","P2_score","P3_score","P4_score","P5_score"),], aes(Cluster, MeanActivation)) +geom_boxplot(aes(fill=Cluster)) + stat_summary(fun.y="mean", col="green") + facet_wrap(~Probe, scales="free") +geom_signif(comparisons = list(c("0","1")), test=t.test, map_signif_level = TRUE)+ geom_text(data=dat_text, mapping=aes(x=-Inf, y=-Inf, label =format(label,digits=3)), hjust=-0.1, vjust=-15)
#ggsave("Vein/vein_ProbesReal_facets.png")
ggsave("Vein/vein_ProbesReal_facets.pdf")

#vio <- ggplot(clusterData[clusterData$Probe %in% c("P1_score","P2_score","P3_score","P4_score","P5_score"),], aes(Probe, MeanActivation)) +geom_boxplot(aes(fill=Cluster)) + stat_summary(fun.y="mean", col="green") + facet_wrap(~Cluster)
#ggsave("vein_ProbesReal_facets_REVERSE.png", height=4,width=9)


pvalsArt = c()

for (probe in c("intermediate_score","lateral_score","small_score")){
    c0 <- subset(clusterData, Cluster == 0 & Probe == probe)[,'MeanActivation']
    c1 <- subset(clusterData, Cluster == 1 & Probe == probe)[,'MeanActivation']

    t_test <- t.test(c0,c1)
    #print(t_test)
   
    pvalsArt <- c(pvalsArt, t_test$p.value)
}

print(pvalsArt)

#vio <- ggplot(clusterData[clusterData$Probe %in% c("black_score","white_score","lateral_score","intermediate_score","small_score"),], aes(Cluster, MeanActivation)) +geom_boxplot(aes(fill=Probe))  
#ggsave("vein_ProbesArtificial.png")

stripLabels <- as_labeller(c("lateral_score"="lateral", "intermediate_score"="intermediate","small_score"="small"))
vio <- ggplot(clusterData[clusterData$Probe %in% c("lateral_score","intermediate_score","small_score"),], aes(Cluster, MeanActivation)) +
geom_boxplot(aes(fill=Cluster)) + 
#stat_summary(fun.y="mean", col="green") + 
scale_fill_manual(values=c("#9E0142","#5E4FA2"))+
facet_wrap(~factor(Probe, c("lateral_score","intermediate_score","small_score")), scales="free", labeller = stripLabels) + 
geom_signif(comparisons = list(c("0","1")), test=t.test, map_signif_level = TRUE, vjust = 0.0, textsize=4, tip_length = 0.02)+ 
theme(strip.text=element_text(size=12,margin=margin(1.5,0,2.5,0), face="bold"),axis.text = element_text(size=12), legend.position="none")+
scale_y_continuous(expand = expansion(mult = c(.05, .06)))
#ggsave("Vein/vein_ProbesArtificial_facets.png", width=6, height=3.5)
ggsave("Vein/vein_ProbesArtificial_facets.pdf", width=6.5, height=3.5)

#vio <- ggplot(clusterData[clusterData$Probe %in% c("black_score","white_score","lateral_score","intermediate_score","small_score"),], aes(Probe, MeanActivation)) +geom_boxplot(aes(fill=Cluster)) + stat_summary(fun.y="mean", col="green") + facet_wrap(~Cluster)
#ggsave("vein_ProbesArtificial_facets_REVERSE.png", height=4,width=9)

clusterData <- read.csv("Compartment/clusters.csv")
print(head(clusterData))

clusterData = subset(clusterData, Cluster !=-1)
#clusterData$Cluster <-factor(clusterData$Cluster, levels=c('9','8','7','6','5','4','3','2','1','0','-1'))
clusterData$Cluster <-factor(clusterData$Cluster, levels=c('9','8','7','6','5','4','3','2','1','0')) #nix unclustered
ggplot(clusterData, aes(fill=Cluster, x=Layer)) + geom_bar(position="fill")  + coord_flip()+ scale_x_reverse()+ guides(fill=guide_legend(reverse=TRUE))+
 scale_fill_manual(values = c("#5E4FA2","#378DBA","#73C7A4","#BEE5A0","#F0F9A8","#FEEDA1","#FDBE6F", "#F57948", "#D8424D", "#9E0042","#919191"))+
theme(panel.background = element_blank()) + ylab("Percentage")
ggsave("Compartment/clusterAnalysis_compartment.pdf", height=4, width=4)

clusterData$Cluster <-factor(clusterData$Cluster, levels=c('0','1','2','3','4','5','6','7','8','9'))
clusterData <- pivot_longer(clusterData, cols=ends_with("_score"), names_to="Probe",values_to="MeanActivation")

#clusterData[] <- lapply(clusterData, gsub, pattern='_score', replacement='')

#vio <- ggplot(clusterData[clusterData$Probe %in% c("P1_score","P2_score","P3_score"),], aes(Cluster, MeanActivation)) +geom_boxplot(aes(fill=Probe)) 
#ggsave("compartment_ProbesReal.png")

print(clusterData)
anovaGroups = list()
for (probe in c("P1_score","P2_score","P3_score")){
    probeIso <- subset(clusterData, Probe == probe)
    #print(probeIso)
    anova <- aov(MeanActivation ~ Cluster, data = probeIso)
    tukey <- TukeyHSD(anova)
    #print(tukey)
    lets <- data.frame(Cluster = c("0","1","2","3","4","5","6","7","8","9"))
    cld <- multcompLetters4(anova, tukey)
    #print(cld)
    cld <- as.data.frame.list(cld$Cluster)

    cld$index <-as.numeric(row.names(cld))
    cld <-cld[order(cld$index),]
    #print(cld)

    lets["Letters"]<-cld$Letters

    #print(as.data.frame(lets))
    anovaGroups <- append(anovaGroups, list(lets))
}


#print(anovaGroups)

dat_text <- data.frame(
    Cluster = c(anovaGroups[[1]]$Cluster,anovaGroups[[2]]$Cluster,anovaGroups[[3]]$Cluster),
    Letters = c(anovaGroups[[1]]$Letters,anovaGroups[[2]]$Letters,anovaGroups[[3]]$Letters),
    Probe = c(rep(c("P1_score"),times=10),rep(c("P2_score"),times=10),rep(c("P3_score"),times=10))
)
#print(dat_text)

stripLabels <- as_labeller(c("P1_score" = "P1","P2_score" = "P2","P3_score" = "P3" ))
vio <- ggplot(clusterData[clusterData$Probe %in% c("P1_score","P2_score","P3_score"),], aes(Cluster, MeanActivation)) +
geom_boxplot(aes(fill=Cluster),outlier.shape=NA) + 
#stat_summary(fun.y="mean", col="green", geom="point",size=1) +  
scale_fill_manual(values = c("#9E0042","#D8424D", "#F57948", "#FDBE6F","#FEEDA1", "#F0F9A8","#BEE5A0","#73C7A4","#378DBA","#5E4FA2"))+
facet_wrap(~Probe, scales="free",labeller = stripLabels) + 
#geom_signif(comparisons = list(c("1","2")), test=t.test, map_signif_level = TRUE, vjust = 0.2, textsize=3.6, tip_length = 0.02) +
#geom_signif(comparisons = list(c("0","1")), test=t.test, map_signif_level = TRUE, vjust = 0.2, textsize=3.6, tip_length = 0.02) +
theme(strip.text=element_text(size=15,margin=margin(1.5,0,2.5,0), face="bold"),axis.text = element_text(size=14), legend.position="none")+
#geom_text(data=dat_text, aes(x=Cluster,y=-Inf, label=Letters), vjust=-23, size=4.5) + 
#geom_text(data=dat_text, mapping=aes(x=-Inf, y=-Inf, label =format(label,digits=3)), hjust=-0.1, vjust=-15)+
#ylim(c(0,0.08))
coord_cartesian(ylim = c(0, 0.08))
ggsave("Compartment/compartment_ProbesReal_facets.pdf", width=13, height=4)


#io <- ggplot(clusterData[clusterData$Probe %in% c("black_score","white_score","blade_score","auricle_score","sheath_score"),], aes(Cluster, MeanActivation)) +geom_boxplot(aes(fill=Probe))  
#ggsave("Compartment/compartment_ProbesArtificial.png")

anovaGroups = list()
for (probe in c("blade_score","sheath_score","auricle_score","background_score")){
    probeIso <- subset(clusterData, Probe == probe)
    #print(probeIso)
    anova <- aov(MeanActivation ~ Cluster, data = probeIso)
    tukey <- TukeyHSD(anova)
    #print(tukey)
    lets <- data.frame(Cluster = c("0","1","2","3","4","5","6","7","8","9"))
    cld <- multcompLetters4(anova, tukey)
    #print(cld)
    cld <- as.data.frame.list(cld$Cluster)

    cld$index <-as.numeric(row.names(cld))
    cld <-cld[order(cld$index),]
    #print(cld)

    lets["Letters"]<-cld$Letters
    #print(as.data.frame(lets))

    anovaGroups <- append(anovaGroups, list(lets))
}

print(anovaGroups)

dat_text <- data.frame(
    Cluster = c(anovaGroups[[1]]$Cluster,anovaGroups[[2]]$Cluster,anovaGroups[[3]]$Cluster,anovaGroups[[4]]$Cluster),
    Letters = c(anovaGroups[[1]]$Letters,anovaGroups[[2]]$Letters,anovaGroups[[3]]$Letters,anovaGroups[[4]]$Letters),
    Probe = c(rep(c("blade_score"),times=10),rep(c("sheath_score"),times=10),rep(c("auricle_score"),times=10),rep(c("background_score"),times=10))
)
print(dat_text)

stripLabels <- as_labeller(c("blade_score"="blade", "sheath_score"="sheath","auricle_score"="auricle","background_score"="background"))
vio <- ggplot(clusterData[clusterData$Probe %in% c("blade_score","sheath_score","auricle_score","background_score"),], aes(Cluster, MeanActivation)) +
geom_boxplot(aes(fill=Cluster),outlier.shape=NA) + 
#stat_summary(fun.y="mean", col="green", geom="point",size=1) +  
scale_fill_manual(values = c("#9E0042","#D8424D", "#F57948", "#FDBE6F","#FEEDA1", "#F0F9A8","#BEE5A0","#73C7A4","#378DBA","#5E4FA2"))+
facet_wrap(~factor(Probe, c("blade_score","sheath_score","auricle_score","background_score")), scales="free", labeller = stripLabels, ncol = 2) + 
theme(strip.text=element_text(size=15,margin=margin(1.5,0,2.5,0), face="bold"), axis.text = element_text(size=14),axis.title=element_text(size=20),legend.position = "none")+
geom_text(data=dat_text, aes(x=Cluster,y=Inf, label=Letters), vjust=1.2, size=4.5)+
scale_y_continuous(expand = expansion(mult = c(.05, .08)))
ggsave("Compartment/compartment_ProbesArtificial_facets.pdf", width=7, height=7)
#ggsave("Compartment/compartment_ProbesArtificial_facets.png", width=7, height=7)

