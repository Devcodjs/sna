#Generate  overlapping communities with WLC algorithm method  and visualize the generated communities using networkx library or gephi. (Alternatively, can also use any of the following tools: Matplotlib, Plotly, ggplot, seaborn, Bokeh)


import networkx as nx
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
import numpy as np
import matplotlib.patches as mpatches

G = nx.erdos_renyi_graph(100, 0.1)    # <-- nodes=100, edge probability=0.1

edges = list(G.edges())

def edge_similarity(e1, e2):
    u1, v1 = e1
    u2, v2 = e2
    set1 = set(G.neighbors(u1)) | set(G.neighbors(v1))
    set2 = set(G.neighbors(u2)) | set(G.neighbors(v2))
    inter = len(set1 & set2)
    union = len(set1 | set2)
    return inter / union if union != 0 else 0

n = len(edges)
sim_matrix = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        sim_matrix[i][j] = edge_similarity(edges[i], edges[j])

clustering = AgglomerativeClustering(n_clusters=3, metric='precomputed', linkage='average')
labels = clustering.fit_predict(1 - sim_matrix)

edge_community = {edges[i]: labels[i] for i in range(len(edges))}

node_communities = {}
for (u, v), c in edge_community.items():
    node_communities.setdefault(u, set()).add(c)
    node_communities.setdefault(v, set()).add(c)

pos = nx.spring_layout(G, k=0.5, seed=42)

colors = []
sizes = []

for node in G.nodes():
    comms = node_communities.get(node, set())
    
    if len(comms) > 1:
        colors.append('black')     # overlapping
        sizes.append(400)          # bigger size
    else:
        c = list(comms)[0] if comms else 0
        colors.append(plt.cm.tab10(c))
        sizes.append(200)

plt.figure(figsize=(10, 8))

nx.draw_networkx_edges(G, pos, alpha=0.3)
nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=sizes)

legend = [
    mpatches.Patch(color=plt.cm.tab10(0), label='Community 0'),
    mpatches.Patch(color=plt.cm.tab10(1), label='Community 1'),
    mpatches.Patch(color=plt.cm.tab10(2), label='Community 2'),
    mpatches.Patch(color='black', label='Overlapping Nodes')
]

plt.legend(handles=legend, loc='center left', bbox_to_anchor=(-0.2, 0.5))

plt.title("Overlapping Communities (Clear Visualization)", fontsize=14)
plt.axis('off')
plt.tight_layout()
plt.show()