# Generate disjoint communities with Louvain method  and visualize the generatedcommunities using networkx library or gephi. (Alternatively, can also use any of the following tools: Matplotlib, Plotly, ggplot, seaborn, Bokeh)


import networkx as nx
import matplotlib.pyplot as plt
import community as community_louvain
import matplotlib.patches as mpatches

G = nx.erdos_renyi_graph(100, 0.08)   # <-- nodes=100, edge probability=0.1

partition = community_louvain.best_partition(G)

pos = nx.spring_layout(G)

communities = set(partition.values())
colors = [partition[node] for node in G.nodes()]

nx.draw(G, pos, node_color=colors, cmap=plt.cm.rainbow,
        node_size=100, with_labels=False)

handles = []
for com in communities:
    handles.append(mpatches.Patch(color=plt.cm.rainbow(com / len(communities)),
                                  label=f'Community {com}'))

plt.legend(handles=handles, loc="best")

plt.title("Louvain Community Detection with Legend")
plt.show()