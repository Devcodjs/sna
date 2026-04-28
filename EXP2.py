#Generate following random graphs and analyze the pros and cons in the contextof large-scale graphs.(1) Erdos-Renyi Model and (2) Albert-Barabasi Model graphs (use networkx library)(3) LFR graphs (use LFR graph source code).

import networkx as nx
import matplotlib.pyplot as plt

n = 100

# 1. Erdos-Renyi Graph
G_er = nx.erdos_renyi_graph(n, 0.05)  # <-- nodes=100, edge probability=0.1

# 2. Barabasi-Albert Graph
G_ba = nx.barabasi_albert_graph(n, 3)

# 3. LFR Benchmark Graph
while True:
    try:
        G_lfr = nx.LFR_benchmark_graph(
            n=100,
            tau1=2.5,
            tau2=1.5,
            mu=0.3,
            average_degree=6,
            min_community=20,
            max_iters=1000,
            seed=None
        )
        break
    except:
        continue

def analyze_graph(G, name):
    print(f"\n{name}")
    print("Nodes:", G.number_of_nodes())
    print("Edges:", G.number_of_edges())
    print("Average Degree:", sum(dict(G.degree()).values()) / G.number_of_nodes())
    print("Density:", nx.density(G))

analyze_graph(G_er, "Erdos-Renyi Graph")
analyze_graph(G_ba, "Barabasi-Albert Graph")
analyze_graph(G_lfr, "LFR Graph")

plt.figure(figsize=(12, 4))

plt.subplot(131)
nx.draw(G_er, node_size=20)
plt.title("Erdos-Renyi")

plt.subplot(132)
nx.draw(G_ba, node_size=20)
plt.title("Barabasi-Albert")

plt.subplot(133)
nx.draw(G_lfr, node_size=20)
plt.title("LFR Graph")

plt.show()