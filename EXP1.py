# Experiment 1. Analyze the network distribution by incorporating the following centrality measures and mention the significance of each of the measures. Centrality measures:   
#Degree centrality,   Betweenness centrality,  Eigenvector centrality.

import networkx as nx
import matplotlib.pyplot as plt
import random

G = nx.erdos_renyi_graph(100, 0.05)  # <-- nodes=100, edge probability=0.1

dc = nx.degree_centrality(G)
bc = nx.betweenness_centrality(G)
ec = nx.eigenvector_centrality(G, max_iter=1000)

print("Degree Centrality")
for i in dc:
    print(i, round(dc[i], 3))

print("\nBetweenness Centrality")
for i in bc:
    print(i, round(bc[i], 3))

print("\nEigenvector Centrality")
for i in ec:
    print(i, round(ec[i], 3))

nx.draw(G, node_size=50, with_labels=False)
plt.show()