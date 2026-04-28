#Gephi is the leading visualization and exploration software for  all kinds of graphs and networks. Exploratory Data Analysis : intuition-oriented analysis by networks manipulations in real time. Link Analysis : revealing the underlying structures of associations between objects. Social Network Analysis : easy creation of social data connectors to map community organizations and small-world networks. Biological Network analysis : representing patterns of biological data. Poster creation: scientific work  promotion with hi-quality printable maps.


import networkx as nx
import matplotlib.pyplot as plt
from networkx.algorithms import community
from sklearn.cluster import DBSCAN
import numpy as np
import csv

# ----------- Graph -----------
G = nx.erdos_renyi_graph(30, 0.1, seed=42)

# ----------- Layouts -----------

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
pos1 = nx.circular_layout(G)
nx.draw(G, pos1, node_size=200)
plt.title("Circular Layout")

plt.subplot(1,2,2)
pos2 = nx.spring_layout(G)
nx.draw(G, pos2, node_size=200)
plt.title("Graphviz-like Layout")

plt.show()

# ----------- Metrics -----------

avg_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()
density = nx.density(G)
clustering = nx.average_clustering(G)
pagerank = nx.pagerank(G)
eigen = nx.eigenvector_centrality(G, max_iter=1000)

# Girvan-Newman
gn = community.girvan_newman(G)
communities = next(gn)

# Modularity
modularity = community.modularity(G, communities)

# Average path length
if nx.is_connected(G):
    avg_path = nx.average_shortest_path_length(G)
else:
    avg_path = "Graph not connected"

# DBSCAN (using adjacency matrix)
adj = nx.to_numpy_array(G)
db = DBSCAN(eps=0.5, min_samples=2).fit(adj)
db_labels = db.labels_

# ----------- Print Results -----------

print("Average Degree:", avg_degree)
print("Density:", density)
print("Clustering Coefficient:", clustering)
print("Modularity:", modularity)
print("PageRank (first 5):", list(pagerank.items())[:5])
print("Eigenvector Centrality (first 5):", list(eigen.items())[:5])
print("Average Path Length:", avg_path)
print("DBSCAN Labels:", db_labels)

# ----------- Export Formats -----------

nx.write_gexf(G, "graph.gexf")
nx.write_gml(G, "graph.gml")
nx.write_graphml(G, "graph.graphml")

# CSV Export
with open("graph.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["source", "target"])
    for u, v in G.edges():
        writer.writerow([u, v])

print("Files exported: GEXF, GML, GraphML, CSV")

# ----------- Import Example -----------

G2 = nx.read_gexf("graph.gexf")