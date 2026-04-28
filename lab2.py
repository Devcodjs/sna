import networkx as nx
import matplotlib.pyplot as plt
from networkx.generators.community import LFR_benchmark_graph

# 1. Erdos-Renyi Model (Random Graph)
# n = nodes, p = probability of edge creation
n_er = 100
p_er = 0.05
G_er = nx.erdos_renyi_graph(n_er, p_er)

# 2. Barabasi-Albert Model (Scale-Free Graph)
# n = nodes, m = edges to attach from a new node to existing nodes
n_ba = 100
m_ba = 2
G_ba = nx.barabasi_albert_graph(n_ba, m_ba)

# 3. LFR Benchmark Graph (Community Structure)
# n = nodes, tau1 = degree exponent, tau2 = community exponent, mu = mixing param
# We use smaller n and specific params to ensure a valid graph is generated
n_lfr = 250
tau1 = 3.0
tau2 = 1.5
mu = 0.1
G_lfr = LFR_benchmark_graph(
    n_lfr, tau1, tau2, mu, average_degree=5, min_community=20, max_iters=500
)

# Visualization
plt.figure(figsize=(15, 5))

plt.subplot(131)
nx.draw(G_er, node_size=20, node_color='blue')
plt.title("Erdos-Renyi")

plt.subplot(132)
nx.draw(G_ba, node_size=20, node_color='red')
plt.title("Barabasi-Albert")

plt.subplot(133)
nx.draw(G_lfr, node_size=20, node_color='green')
plt.title("LFR Benchmark")

plt.tight_layout()
plt.show()