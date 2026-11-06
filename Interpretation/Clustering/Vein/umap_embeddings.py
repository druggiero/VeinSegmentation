import umap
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

embedList = latents.loc[:,~latents.columns.isin(["Layer","Filter_ID", "P1_score","P2_score","P3_score","P4_score","P5_score", "lateral_score","intermediate_score","small_score"])].values.tolist()
print(embedList[0])
print(len(embedList[0]))

#reducer = umap.UMAP(random_state=42, min_dist=0.1, n_components=2)
#reducer = umap.UMAP(random_state=2321, min_dist=0.35, n_components=2, unique=True, init="random")


reducer = umap.UMAP(random_state=2321, min_dist=0.28, n_components=2, unique=True, init="random")

#reducer = umap.UMAP(random_state=42, min_dist=0.1, n_components=3)
reducer.fit(embedList)

embedding = reducer.transform(embedList)
assert(np.all(embedding == reducer.embedding_))

#embedding[:, 0] *= -1
#embedding[:, 1] *= -1

'''
from sklearn.manifold import trustworthiness
trustworthiness(X, embedding, n_neighbors=15)

# flip X-axis
embedding[:, 0] *= -1

# flip Y-axis
embedding[:, 1] *= -1

'''

#fig = plt.figure()
#ax = fig.add_subplot(projection='3d')

axisLabelSize = 17
titleSize = 18

plt.figure(figsize=(4.5,3.5),dpi=300)
plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['Layer'].values.tolist(), cmap='brg', s=2.5)
#plt.scatter(embedding[:, 0], embedding[:, 1], zs=embedding[:, 2], c=latents['Layer'].values.tolist(), cmap='brg', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
plt.colorbar(boundaries=np.arange(10)-0.5).set_ticks(np.arange(9))
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
#plt.title('UMAP projection of Embeddings', fontsize=12)
plt.savefig('act_embeddings_128x5.pdf')
plt.clf()

clusterable_embedding = umap.UMAP(
    n_neighbors=30,
    min_dist=0.0,
    n_components=2,
    random_state=42,
).fit_transform(embedList)


plt.scatter(clusterable_embedding[:, 0], clusterable_embedding[:, 1], c=latents['Layer'].values.tolist(), cmap='brg', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
plt.colorbar()
plt.title('UMAP projection of Embeddings -Clusterable', fontsize=14)
plt.savefig('act_embeddings_128x5_clusterable.png')
plt.clf()

plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['P1_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - P1', fontsize=titleSize)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
plt.savefig('meanActivation_P1_score.pdf')
plt.clf()

plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['P2_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - P2', fontsize=titleSize)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
plt.savefig('meanActivation_P2_score.pdf')
plt.clf()

plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['P3_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - P3', fontsize=titleSize)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
plt.savefig('meanActivation_P3_score.pdf')
plt.clf()

plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['P4_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - P4', fontsize=titleSize)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
plt.savefig('meanActivation_P4_score.pdf')

plt.clf()

plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['P5_score'].values.tolist(), cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - P5', fontsize=titleSize)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
plt.savefig('meanActivation_P5_score.pdf')
plt.clf()

plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['lateral_score'].values.tolist(),cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - A1: Lateral', fontsize=titleSize)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
plt.savefig('meanActivation_A1_lateral_score.pdf')
plt.clf()


plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['intermediate_score'].values.tolist(),cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - A2: Intermed.', fontsize=titleSize)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
plt.savefig('meanActivation_A2_intermediate_score.pdf')
plt.clf()



plt.scatter(embedding[:, 0], embedding[:, 1], c=latents['small_score'].values.tolist(),cmap='Greens', s=2.5)
plt.gca().set_aspect('auto', 'datalim')
cb = plt.colorbar()
cb.ax.tick_params(labelsize=axisLabelSize)
plt.title('Mean Activation - A3: Small', fontsize=titleSize)
plt.xticks([])
plt.xlabel("UMAP 1", fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2", fontsize=axisLabelSize)
plt.savefig('meanActivation_A3_small_score.pdf')
plt.clf()

labels = hdbscan.HDBSCAN(
    min_samples=1,
    min_cluster_size=100,
).fit_predict(clusterable_embedding)

plt.clf()

swapClusters = {0: 1, 1: 0, -1:-1}
labels = np.array([swapClusters.get(label, label) for label in labels])

clustered = (labels >= 0)
print(labels)

plt.scatter(clusterable_embedding[~clustered, 0],
            clusterable_embedding[~clustered, 1],
            color=(0.5, 0.5, 0.5),
            alpha=0.7, s=2.5)

plt.scatter(clusterable_embedding[clustered, 0],
            clusterable_embedding[clustered, 1],
            c=labels[clustered],
            s=2.5,
            cmap='Spectral')
plt.colorbar(boundaries=np.arange(8)-0.5).set_ticks(np.arange(7))
plt.gca().set_aspect('auto', 'datalim')
plt.savefig('act_embeddings_128x5_clusters.png')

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
plt.colorbar(boundaries=np.arange(8)-0.5).set_ticks(np.arange(7))
plt.gca().set_aspect('auto', 'datalim')
plt.xticks([])
plt.xlabel("UMAP 1",fontsize=axisLabelSize)
plt.yticks([])
plt.ylabel("UMAP 2",fontsize=axisLabelSize)
plt.savefig('act_embeddings_128x5_clusters_ogEmbed.pdf')

latents["Cluster"]=labels
embeddingDF = pd.DataFrame(embedding, columns=['UMAP1', 'UMAP2'])
latents["UMAP1"] = embeddingDF["UMAP1"]
latents["UMAP2"] = embeddingDF["UMAP2"]
print(latents.head())

latents[["Layer","Filter_ID","Cluster","UMAP1","UMAP2","P1_score","P2_score","P3_score","P4_score","P5_score","lateral_score","intermediate_score","small_score"]].to_csv("clusters.csv", index=False)