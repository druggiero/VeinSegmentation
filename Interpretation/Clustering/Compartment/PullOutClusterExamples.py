import pandas as pd
import os
import numpy as np
import random
import shutil
from PIL import Image
import time


clusters = pd.read_csv("clusters.csv")
#print(clusters)

for c in range(10):
    filtersList = []

    filters = clusters.loc[clusters['Cluster'] == c]
    print(filters)
    for f in filters["Filter_ID"].items():
        filtID = list(f)[1].split("_")
        filtersList.append(filtID)

    filtNum = len(filtersList)
    sampleFilts = random.sample(filtersList,8)

    dir = "SampleFilts/"+str(c)+"/"
    os.makedirs(dir, exist_ok=True)

    for s in sampleFilts:
        for p in range(3):
            src = "../../Visualizations/Compartment/ActivationMaps/viridis/probe_"+str(p+1)+"/" + s[0] + "/" + s[0]+"_"+s[1].zfill(4)+".png"
            shutil.copyfile(src, dir+s[0]+"_"+s[1]+"_"+str(p+1)+".png")

time.sleep(7)

for c in range(10):
    for l in os.listdir("SampleFilts/"+str(c)+"/"):
        if(l.endswith(".png")):
            im = Image.open("SampleFilts/"+str(c)+"/"+l)
            im = im.resize((512,288))
            im.save("SampleFilts/"+str(c)+"/"+l)

    os.chdir("SampleFilts/"+str(c)+"/")
    os.system("magick montage -geometry +1+1 -background #ffffff -tile 3 *.png out.png")
    os.chdir("../../")