# Experiment:
# Show the number of predicted links with following link prediction methods:
# 1) Cosine Similarity (Salton Index)
# 2) Adamic-Adar Index
# 3) Jaccard Coefficient
# 4) Preferential Attachment
# 5) Resource Allocation Index

import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

G = nx.erdos_renyi_graph(30, 0.1, seed=42)

pos = nx.spring_layout(G, k=0.6, seed=42)

plt.figure(figsize=(10, 8))

nx.draw_networkx_edges(G, pos, edge_color='lightgray', width=1, alpha=0.6)

nx.draw_networkx_nodes(G, pos, node_color='skyblue', node_size=500)


non_edges = list(nx.non_edges(G))

# Cosine Similarity
def cosine(G, u, v):
    common = len(list(nx.common_neighbors(G, u, v)))
    deg_u = G.degree(u)
    deg_v = G.degree(v)
    if deg_u * deg_v == 0:
        return 0
    return common / ((deg_u * deg_v) ** 0.5)

cosine_pred = [(u, v) for u, v in non_edges if cosine(G, u, v) > 0]

# Adamic-Adar
aa = list(nx.adamic_adar_index(G))
aa_pred = [x for x in aa if x[2] > 0]

# Jaccard
jc = list(nx.jaccard_coefficient(G))
jc_pred = [x for x in jc if x[2] > 0]

# Preferential Attachment
pa = list(nx.preferential_attachment(G))
pa_pred = [x for x in pa if x[2] > 0]

# Resource Allocation
ra = list(nx.resource_allocation_index(G))
ra_pred = [x for x in ra if x[2] > 0]


print("\nNumber of Predicted Links:")
print("Cosine Similarity:", len(cosine_pred))
print("Adamic-Adar:", len(aa_pred))
print("Jaccard:", len(jc_pred))
print("Preferential Attachment:", len(pa_pred))
print("Resource Allocation:", len(ra_pred))


top_preds = sorted(jc, key=lambda x: x[2], reverse=True)[:8]
pred_edges = [(u, v) for u, v, p in top_preds]

nx.draw_networkx_edges(
    G, pos,
    edgelist=pred_edges,
    edge_color='red',
    width=2,
    style='dashed'
)

nx.draw_networkx_labels(G, pos, font_size=8)

legend = [
    mpatches.Patch(color='skyblue', label='Nodes'),
    mpatches.Patch(color='lightgray', label='Existing Edges'),
    mpatches.Patch(color='red', label='Predicted Links (Top Jaccard)')
]

plt.legend(handles=legend, loc='upper left')

plt.title("Link Prediction Visualization + Counts", fontsize=14)
plt.axis('off')
plt.tight_layout()
plt.show()