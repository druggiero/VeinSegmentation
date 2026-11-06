import umap
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import hdbscan

labels = []

print("loading file...")
latents = pd.read_csv("embeddings.csv", header=0)
print("latents loaded")

artificials = pd.read_csv("artificial_probe_scores.csv", header=0)
latents = latents.merge(artificials)

print(latents.head())
embedList = latents.loc[:,~latents.columns.isin(["Layer","Filter_ID", "P1_score","P2_score","P3_score", "auricle_score","blade_score","sheath_score","background_score"])].values.tolist()

#reducer = umap.UMAP(random_state=9991, min_dist=0.36, n_components=2, n_neighbors=50, unique=True, init="random")
#reducer = umap.UMAP(random_state=662, min_dist=0.4, n_components=2,  n_neighbors=35, unique=True, init="random")
#reducer = umap.UMAP(random_state=701, min_dist=0.4, n_components=2,  n_neighbors=40, unique=True, init="random")


#reducer = umap.UMAP(random_state=709, min_dist=0.28, n_components=2,  n_neighbors=40, unique=True, init="random")
reducer = umap.UMAP(random_state=710, min_dist=0.28, n_components=2,  n_neighbors=40, unique=True, init="random")

reducer.fit(embedList)
embedding = reducer.transform(embedList)
assert(np.all(embedding == reducer.embedding_))

embedding =  embedding[:, [1, 0]] 

# Flip Y-axis
embedding[:, 1] *= -1

# Flip X-axis
embedding[:, 0] *= -1

axisLabelSize = 17
titleSize = 18

plt.figure(figsize=(4.5,3.5),dpi=300)
plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['Layer'].values.tolist(), cmap='brg', s=2.5)
#plt.scatter(embedding[:, 0], embedding[:, 1], zs=embedding[:, 2], c=latents['Layer'].values.tolist(), cmap='brg', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
plt.colorbar(boundaries=np.arange(10)-0.5).set_ticks(np.arange(9))

#plt.title('UMAP projection of Embeddings', fontsize=titleSize)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)

#plt.show()
plt.savefig('act_embeddings_128x3.pdf')

clusterable_embedding = umap.UMAP(
    n_neighbors=30,
    min_dist=0.0,
    n_components=2,
    random_state=42,
).fit_transform(embedList)

plt.clf()

plt.scatter(clusterable_embedding[:, 0], clusterable_embedding[:, 1], c=latents['Layer'].values.tolist(), cmap='brg', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
plt.colorbar()
plt.title('UMAP projection of Embeddings - Clusterable', fontsize=14)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
#plt.show()
plt.savefig('act_embeddings_128x3_clusterable.pdf')

plt.clf()

plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['P1_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - P1', fontsize=14)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
#plt.show()
plt.savefig('P1_meanActivation_score.pdf')

plt.clf()

plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['P2_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - P2', fontsize=14)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
#plt.show()
plt.savefig('P2_meanActivation_score.pdf')

plt.clf()

plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['P3_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - P3', fontsize=14)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
#plt.show()
plt.savefig('P3_meanActivation_score.pdf')
plt.clf()



plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['blade_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - A1: Blade', fontsize=14)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
#plt.show()
plt.savefig('A1_blade_meanActivation_score.pdf')
plt.clf()


plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['auricle_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - A2: Auricle', fontsize=14)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
#plt.show()
plt.savefig('A2_auricle_meanActivation_score.pdf')

plt.clf()



plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['sheath_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - A3: Sheath', fontsize=14)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
#plt.show()
plt.savefig('A3_sheath_meanActivation_score.pdf')
plt.clf()

plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['background_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - A4: Background', fontsize=14)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
#plt.show()
plt.savefig('A4_background_meanActivation_score.pdf')
plt.clf()



#10 clusters:
labels = hdbscan.HDBSCAN(
    min_samples=40,
    min_cluster_size=130, 
).fit_predict(clusterable_embedding)


#for 9 clusters...
'''
labels = hdbscan.HDBSCAN(
    min_samples=40,
    min_cluster_size=140, 
).fit_predict(clusterable_embedding)
'''

swapClusters = {7: 0, 0:1, 4:2, 5:3, 2:4, 1:5, 6:6, 8:7, 9:8, 3:9, -1:-1}
labels = np.array([swapClusters.get(label, label) for label in labels])

clustered = (labels >= 0)

plt.scatter(clusterable_embedding[~clustered, 0],
            clusterable_embedding[~clustered, 1],
            color=(0.5, 0.5, 0.5),
            alpha=0.7, s=2.5)

plt.scatter(clusterable_embedding[clustered, 0],
            clusterable_embedding[clustered, 1],
            c=labels[clustered],
            s=2.5,
            cmap='Spectral')
plt.colorbar(boundaries=np.arange(11)-0.5).set_ticks(np.arange(10))
plt.gca().set_aspect('auto', 'datalim')
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
plt.savefig('act_embeddings_128x5_clusters.pdf')

plt.clf()

clustered = (labels >= 0)
plt.scatter(embedding[~clustered, 0],
            embedding[~clustered, 1],
            color=(0.5, 0.5, 0.5),
            alpha=0.7, s=2.5)

plt.scatter(embedding[clustered, 0],
            embedding[clustered, 1],
            c=labels[clustered],
            s=2.5,
            cmap='Spectral')
plt.colorbar(boundaries=np.arange(11)-0.5).set_ticks(np.arange(10))
plt.gca().set_aspect('auto', 'datalim')
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
plt.savefig('act_embeddings_128x5_clusters_ogEmbed.pdf')

latents["Cluster"]=labels

embeddingDF = pd.DataFrame(embedding, columns=['UMAP1', 'UMAP2'])
latents["UMAP1"] = embeddingDF["UMAP1"]
latents["UMAP2"] = embeddingDF["UMAP2"]

print(latents.head())

latents[["Layer","Filter_ID","Cluster","UMAP1","UMAP2","P1_score","P2_score","P3_score", "background_score","blade_score","sheath_score","auricle_score"]].to_csv("clusters.csv", index=False)
