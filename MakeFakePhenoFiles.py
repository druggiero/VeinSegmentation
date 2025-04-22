#use with discretion! Will delete files!

import os

modelDir = "05.15.24_03.17PM_143"
maskDirectory = "D:/Box/LeafImages/OutputMasks"

for family in os.listdir(maskDirectory + "/" + modelDir):
    for file in os.listdir(maskDirectory + "/" + modelDir + "/" + family):
        if(not (file.endswith("compartments.png") or file.endswith("phenotyping.csv"))):
            imgName = os.path.split(file)[-1].split(".")[0]
            phenoFile = maskDirectory + "/" + modelDir + "/" + family+"/"+imgName+"_phenotyping.csv"

            if (os.path.isfile(phenoFile)==False):
                print("Making placeholder PhenoFile", phenoFile)
                o = open(phenoFile, "w")
                o.write("Family,Leaf,Half,WiDivName,Ear,Year,"+
                    "VeinPixDensity_Blade,VeinPixDensity_Sheath," +
                    "LateralPixDensity_Blade,LateralPixDensity_Sheath,"+
                    "IntermediatePixDensity_Blade,IntermediatePixDensity_Sheath,"+
                    "SmallPixDensity_Blade,SmallPixDensity_Sheath,"+
                    "FusionPixDensity_Blade,FusionPixDensity_Sheath,"+
                    "TransversePixDensity_Blade,TransversePixDensity_Sheath,"+
                    "Transverse_cm2_Blade,Transverse_cm2_Sheath,"+
                    "LongVeins_cm_Blade,LongVeins_cm_Sheath," +
                    "IVD_mm_CenterCenter_Blade,IVD_mm_CenterCenter_Sheath," +
                    "IVD_mm_CenterCenter_StdDev_Blade,IVD_mm_CenterCenter_StdDev_Sheath," + 
                    "IVD_mm_EdgeEdge_Blade,IVD_mm_EdgeEdge_Sheath," +
                    "IVD_mm_EdgeEdge_StdDev_Blade,IVD_mm_EdgeEdge_StdDev_Sheath," +
                    "Lateral_IVD_mm_EdgeEdge_Blade,Lateral_IVD_mm_EdgeEdge_Sheath," +
                    "InterPerLateralPair_Blade,InterPerLateralPair_Sheath," +
                    "SmallInterPerLateralPair_Blade,SmallInterPerLateralPair_Sheath," +
                    "SmallInter_IVD_mm_CenterCenter_Blade"+ "\n")
                
                o.write(str(family)+","+ "\n")
                o.close()
            else:
                print("real pheno file:", phenoFile)
