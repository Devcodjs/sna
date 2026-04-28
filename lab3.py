import networkx as nx

G = nx.read_gml("karate.gml", label="id")

avg_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()
density = nx.density(G)
avg_clustering = nx.average_clustering(G)
pagerank = max(nx.degree_centrality(G).items(), key=lambda x: x[1])
eigenvector = max(nx.eigenvector_centrality(G, max_iter=1000).items(), key=lambda x: x[1])
avg_path = nx.average_shortest_path_length(G)

communities = nx.community.greedy_modularity_communities(G)

print("Average Degree:", avg_degree)
print("Graph Density:", density)
print("Average Clustering Coefficient:", avg_clustering)
print("Highest PageRank (Degree Approx):", pagerank)
print("Highest Eigenvector Centrality:", eigenvector)
print("Average Path Length:", avg_path)
print("Modularity Communities:", len(communities))

nx.write_gexf(G, "karate.gexf")
nx.write_graphml(G, "karate.graphml")
nx.write_gml(G, "karate_export.gml")
nx.write_edgelist(G, "karate.csv", delimiter=",")

print("\nExported Formats: GEXF, CSV, GML, GraphML")