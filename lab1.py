import networkx as nx

G = nx.read_gml("karate.gml", label="id")

d = nx.degree_centrality(G)
b = nx.betweenness_centrality(G)
e = nx.eigenvector_centrality(G)

print("Highest Degree Centrality:", max(d.items(), key=lambda x: x[1]))
print("Highest Betweenness Centrality:", max(b.items(), key=lambda x: x[1]))
print("Highest Eigenvector Centrality:", max(e.items(), key=lambda x: x[1]))