import networkx as nx
from collections import defaultdict
from networkx.algorithms import community

# -------------------------------
# WLC-style overlapping detection
# -------------------------------
def get_overlapping_communities(G):
    L = nx.line_graph(G)
    edge_comms = community.greedy_modularity_communities(L)

    node_comms = defaultdict(set)
    for i, comm in enumerate(edge_comms):
        for u, v in comm:
            node_comms[u].add(i)
            node_comms[v].add(i)
    return node_comms


# -------------------------------
# Extended Modularity
# -------------------------------
def extended_modularity(G, node_comms):
    m = G.number_of_edges()
    Q = 0

    for i in G.nodes():
        for j in G.nodes():
            A = 1 if G.has_edge(i, j) else 0
            ki = G.degree(i)
            kj = G.degree(j)

            Oi = len(node_comms[i])
            Oj = len(node_comms[j])

            shared = len(node_comms[i].intersection(node_comms[j]))

            if Oi * Oj > 0:
                Q += (A - (ki * kj) / (2*m)) * (shared / (Oi * Oj))

    return Q / (2*m)


# -------------------------------
# ANUI
# -------------------------------
def compute_anui(G, node_comms):
    comm_groups = defaultdict(set)

    for node, comms in node_comms.items():
        for c in comms:
            comm_groups[c].add(node)

    total_score = 0

    for nodes in comm_groups.values():
        subG = G.subgraph(nodes)
        internal_edges = subG.number_of_edges()
        total_possible = len(nodes) * (len(nodes)-1) / 2

        if total_possible > 0:
            total_score += internal_edges / total_possible

    return total_score / len(comm_groups)


# -------------------------------
# KARATE GRAPH
# -------------------------------
print("===== KARATE GRAPH =====")

G1 = nx.karate_club_graph()
comms1 = get_overlapping_communities(G1)

print("Extended Modularity:", extended_modularity(G1, comms1))
print("ANUI:", compute_anui(G1, comms1))


# -------------------------------
# LFR GRAPH (FINAL FIXED)
# -------------------------------
print("\n===== LFR GRAPH =====")

G2 = nx.LFR_benchmark_graph(
    n=250,
    tau1=2,
    tau2=1.5,
    mu=0.3,
    average_degree=6,     
    min_community=20,
    max_iters=10000,
    seed=42
)

print("LFR generated successfully!")

comms2 = get_overlapping_communities(G2)

print("Extended Modularity:", extended_modularity(G2, comms2))
print("ANUI:", compute_anui(G2, comms2))