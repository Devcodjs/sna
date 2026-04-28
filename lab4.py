import networkx as nx
import community as community_louvain
import matplotlib.pyplot as plt

G = nx.read_gml("karate.gml", label="id")

partition = community_louvain.best_partition(G)

nx.draw(G, node_color=list(partition.values()), with_labels=True)

plt.show()