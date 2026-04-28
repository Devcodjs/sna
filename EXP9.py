# Experiment 9:
# Analyze performance of link prediction methods using:
# 1) Precision
# 2) ROC Curve and AUC

import networkx as nx
import random
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

# ----------- Generate Graph -----------
G = nx.erdos_renyi_graph(40, 0.1, seed=42)

# ----------- Train-Test Split -----------
edges = list(G.edges())
random.shuffle(edges)

test_size = int(0.2 * len(edges))
test_edges = edges[:test_size]
train_edges = edges[test_size:]

G_train = nx.Graph()
G_train.add_nodes_from(G.nodes())
G_train.add_edges_from(train_edges)

# Negative samples
non_edges = list(nx.non_edges(G_train))
false_edges = random.sample(non_edges, len(test_edges))

# ----------- Methods -----------
methods = {
    "Jaccard": list(nx.jaccard_coefficient(G_train)),
    "Adamic-Adar": list(nx.adamic_adar_index(G_train)),
    "Preferential Attachment": list(nx.preferential_attachment(G_train)),
    "Resource Allocation": list(nx.resource_allocation_index(G_train))
}

plt.figure(figsize=(8,6))

# ----------- Evaluation -----------
for name, preds in methods.items():
    score_dict = {(u, v): p for u, v, p in preds}

    y_true = []
    y_score = []

    # Positive edges
    for (u, v) in test_edges:
        y_true.append(1)
        y_score.append(score_dict.get((u, v), score_dict.get((v, u), 0)))

    # Negative edges
    for (u, v) in false_edges:
        y_true.append(0)
        y_score.append(score_dict.get((u, v), score_dict.get((v, u), 0)))

    # ----------- Precision -----------
    predicted = [1 if s > 0 else 0 for s in y_score]
    tp = sum(1 for i in range(len(y_true)) if y_true[i]==1 and predicted[i]==1)
    precision = tp / max(sum(predicted), 1)

    # ----------- ROC + AUC -----------
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    print(f"{name} -> Precision: {precision:.3f}, AUC: {auc:.3f}")

    # Plot ROC curve
    plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.2f})")

# Random baseline
plt.plot([0,1], [0,1], 'k--', label='Random')

# ----------- Graph Styling -----------
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.title("ROC Curve for Link Prediction Methods")
plt.legend(loc="lower right")
plt.grid(True)

plt.show()