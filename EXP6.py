# Experiment 6:
# Analyze the quality of communities detected with WLC method with following experimental setup:
# • Quality measures: ANUI, Extended Modularity

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import AgglomerativeClustering
import matplotlib.patches as mpatches

G = nx.erdos_renyi_graph(100, 0.1) # <-- nodes=100, edge probability=0.1

def edge_similarity(G, e1, e2):
    u1, v1 = e1
    u2, v2 = e2
    n1 = set(G.neighbors(u1)) | set(G.neighbors(v1))
    n2 = set(G.neighbors(u2)) | set(G.neighbors(v2))
    inter = len(n1 & n2)
    union = len(n1 | n2)
    return inter / union if union != 0 else 0

def overlapping_communities(G, n_clusters=3):
    edges = list(G.edges())
    n = len(edges)
    sim = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            sim[i][j] = edge_similarity(G, edges[i], edges[j])

    clustering = AgglomerativeClustering(n_clusters=n_clusters, metric='precomputed', linkage='average')
    labels = clustering.fit_predict(1 - sim)

    edge_comm = {edges[i]: labels[i] for i in range(n)}

    node_comm = {}
    for (u, v), c in edge_comm.items():
        node_comm.setdefault(u, set()).add(c)
        node_comm.setdefault(v, set()).add(c)

    return node_comm

node_comm = overlapping_communities(G, 3)

pos = nx.spring_layout(G, seed=42)

colors = []
sizes = []

for node in G.nodes():
    comms = node_comm.get(node, set())
    if len(comms) > 1:
        colors.append('black')
        sizes.append(400)
    else:
        c = list(comms)[0] if comms else 0
        colors.append(plt.cm.tab10(c))
        sizes.append(200)

plt.figure(figsize=(10, 7))

nx.draw_networkx_edges(G, pos, alpha=0.3)
nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=sizes)

legend = [
    mpatches.Patch(color=plt.cm.tab10(0), label='Community 0'),
    mpatches.Patch(color=plt.cm.tab10(1), label='Community 1'),
    mpatches.Patch(color=plt.cm.tab10(2), label='Community 2'),
    mpatches.Patch(color='black', label='Overlapping Nodes (Multiple Communities)')
]

plt.legend(handles=legend, loc='center left', bbox_to_anchor=(-0.3, 0.5), fontsize=10)

plt.title("Overlapping Communities with Color Meaning", fontsize=14)
plt.axis('off')
plt.tight_layout()
plt.show()