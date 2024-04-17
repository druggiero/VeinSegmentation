import pandas as pd
pheno = pd.read_csv("phenotyping.csv")
names = pd.read_csv("NameSort.csv")

print(pheno)
print(names)

joined= pd.merge(pheno, names, on='SortNum', how='inner')
print(joined)
##clearly if you had multiple measurements... insteaf of dropping those here you would want to average them, I think
#print(joined["Leaf"])
print(joined.columns)
joined = joined.drop(["SortNum", " Section", " Sample"], axis=1)
joined.drop(joined.columns[0], axis=1, inplace=True)
joined.insert(0, "Taxa", joined["Plant Name"])
joined = joined.drop(["Plant Name"], axis = 1)
print(joined)
joined.to_csv("FarmPhenos.tsv", sep="\t", index= False)

