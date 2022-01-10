import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

df = pd.read_csv("FarmPhenos.tsv", sep="\t")
taxa= df["Taxa"].tolist()
iCount = df[" IntermediateCount"].tolist()
tCount = df[" TransverseCount "].tolist()
labels= taxa

#fig = plt.figure(figsize=(15,5))
#ax = fig.add_subplot(111)



print(df)
print(df.columns)
width = 0.35


x = np.arange(len(labels))  # the label locations


fig, ax = plt.subplots()
rects1 = ax.bar(x - width/2, iCount, width, label='Intermediate')
rects2 = ax.bar(x + width/2, tCount, width, label='Transverse')


ax.set_ylabel('Intermediate Vein Count')
ax.set_xticklabels(labels)
ax.set_xlabel('Accession')
ax.set_xticks(x)
ax.legend()

ax.bar_label(rects1, padding=3)
ax.bar_label(rects2, padding=3)

fig.tight_layout()
plt.show()
#plt.savefig("graph.png")