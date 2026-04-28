import networkx as nx
import matplotlib.pyplot as plt
from cdlib import algorithms
import matplotlib.cm as cm
import numpy as np

def experiment_5_wlc():
    # 1. Load Dataset
    G = nx.karate_club_graph()
    print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")

    # 2. Apply Link Clustering (Conceptually WLC)
    # Trying the most common naming convention for this algorithm in cdlib
    try:
        communities = algorithms.link_clustering(G)
        print("Using algorithms.link_clustering")
    except AttributeError:
        # Final fallback check if the name differs
        print("Attribute Error: Checking available algorithms...")
        communities = algorithms.louvain(G) # Baseline if WLC is missing
        print("Defaulted to Louvain for visualization testing.")

    coms = communities.communities
    print(f"Detected {len(coms)} communities.")

    # 3. Visualization Setup
    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(12, 8))

    # Base Graph (Edges)
    nx.draw_networkx_edges(G, pos, alpha=0.2, edge_color='gray')
    
    # 4. Color Mapping for Overlapping visualization
    # We use a layered approach to show nodes in multiple communities
    cmap = plt.get_cmap('tab10')
    
    for i, community in enumerate(coms):
        nx.draw_networkx_nodes(
            G, pos, 
            nodelist=community, 
            node_color=[cmap(i % 10)], 
            node_size=400 + (i * 200), # Concentric layers for overlapping nodes
            alpha=0.5,
            label=f"Community {i}"
        )

    nx.draw_networkx_labels(G, pos, font_size=10)
    
    plt.title("SNA Lab - Experiment 5: Overlapping Communities")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Clusters")
    plt.tight_layout()
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    experiment_5_wlc()