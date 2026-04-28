import networkx as nx
from collections import defaultdict
from networkx.algorithms import community
from itertools import combinations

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
# Membership similarity
# -------------------------------
def membership_similarity(node_comms, u, v):
    Cu = node_comms[u]
    Cv = node_comms[v]

    if len(Cu.union(Cv)) == 0:
        return 0

    return len(Cu.intersection(Cv)) / len(Cu.union(Cv))


# -------------------------------
# Fuzzy Rand Index
# -------------------------------
def fuzzy_rand_index(G, comms_pred, comms_true):
    pairs = list(combinations(G.nodes(), 2))
    total = 0

    for u, v in pairs:
        s1 = membership_similarity(comms_pred, u, v)
        s2 = membership_similarity(comms_true, u, v)

        total += (1 - abs(s1 - s2))

    return total / len(pairs)


# -------------------------------
# KARATE GRAPH
# -------------------------------
print("===== KARATE GRAPH =====")

G1 = nx.karate_club_graph()

true_comms_karate = defaultdict(set)
for node in G1.nodes():
    true_comms_karate[node].add(G1.nodes[node]['club'])

pred_comms_karate = get_overlapping_communities(G1)

print("Fuzzy Rand Index:", fuzzy_rand_index(G1, pred_comms_karate, true_comms_karate))


# -------------------------------
# LFR GRAPH (STABLE PARAMETERS)
# -------------------------------
print("\n===== LFR GRAPH =====")

G2 = nx.LFR_benchmark_graph(
    n=120,
    tau1=2,
    tau2=1.5,
    mu=0.4,
    average_degree=4,
    min_community=5,
    max_iters=5000,
    seed=42
)

print("LFR generated successfully!")

# ✅ FIXED GROUND TRUTH
true_comms_lfr = defaultdict(set)
for node in G2.nodes():
    true_comms_lfr[node] = set(G2.nodes[node]['community'])

# Predicted
pred_comms_lfr = get_overlapping_communities(G2)

print("Fuzzy Rand Index:", fuzzy_rand_index(G2, pred_comms_lfr, true_comms_lfr))