import networkx as nx
import matplotlib.pyplot as plt

from networkx.algorithms.link_prediction import (
    adamic_adar_index,
    jaccard_coefficient,
    preferential_attachment,
    resource_allocation_index
)

# -----------------------------
# 1. Load graph (SAFE OPTION)
# -----------------------------
# OPTION A (recommended, no file issues)
G = nx.karate_club_graph()

# OPTION B (if you REALLY want gml file)
# G = nx.read_gml("karate.gml", label=None)

G = G.to_undirected()

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

# -----------------------------
# 2. Non-existing edges
# -----------------------------
non_edges = list(nx.non_edges(G))

# -----------------------------
# 3. Salton Index (Cosine equivalent)
# -----------------------------
def salton_index(G, u, v):
    cn = len(list(nx.common_neighbors(G, u, v)))
    if cn == 0:
        return 0
    return cn / ((G.degree(u) * G.degree(v)) ** 0.5)

salton_scores = [(u, v, salton_index(G, u, v)) for u, v in non_edges]

# -----------------------------
# 4. Other methods
# -----------------------------
adamic_scores = list(adamic_adar_index(G, non_edges))
jaccard_scores = list(jaccard_coefficient(G, non_edges))
pa_scores = list(preferential_attachment(G, non_edges))
ra_scores = list(resource_allocation_index(G, non_edges))

# -----------------------------
# 5. Top-K helper
# -----------------------------
def top_k(scores, k=10):
    return sorted(scores, key=lambda x: x[2], reverse=True)[:k]

K = 10

salton_top = top_k(salton_scores, K)
adamic_top = top_k(adamic_scores, K)
jaccard_top = top_k(jaccard_scores, K)
pa_top = top_k(pa_scores, K)
ra_top = top_k(ra_scores, K)

# -----------------------------
# 6. Print results
# -----------------------------
def print_results(name, results):
    print(f"\n===== {name} (Top {K}) =====")
    for u, v, score in results:
        print(f"{u} -- {v} : {score:.4f}")

print_results("Salton Index", salton_top)
print_results("Adamic-Adar", adamic_top)
print_results("Jaccard", jaccard_top)
print_results("Preferential Attachment", pa_top)
print_results("Resource Allocation", ra_top)

# -----------------------------
# 7. Visualization
# -----------------------------
plt.figure(figsize=(8, 4))
pos = nx.spring_layout(G, seed=42)

plt.subplot(1, 2, 1)
nx.draw(G, pos, with_labels=True, node_size=300, font_size=8)
plt.title("Karate Graph")

plt.subplot(1, 2, 2)
nx.draw(G, pos, with_labels=True, node_size=300, font_size=8)

for u, v, _ in jaccard_top:
    plt.plot([pos[u][0], pos[v][0]],
             [pos[u][1], pos[v][1]],
             'r--', alpha=0.6)

plt.title("Predicted Links (Jaccard)")
plt.tight_layout()
plt.show()