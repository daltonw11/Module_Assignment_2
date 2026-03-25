import os
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations

from cleaning import load_and_clean_data

# -----------------------------
# 1) Load cleaned data
# -----------------------------
df, data = load_and_clean_data()

base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, "data")
figures_dir = os.path.join(base_dir, "figures")

os.makedirs(data_dir, exist_ok=True)
os.makedirs(figures_dir, exist_ok=True)

# -----------------------------
# 2) Build edge list
# -----------------------------
edges = []

for season, group in data.groupby("num_season"):
    contestants = sorted(group["contestant_name"].unique())

    # connect every pair of contestants from the same season
    for a, b in combinations(contestants, 2):
        edges.append((a, b, season))

edges_df = pd.DataFrame(edges, columns=["source", "target", "season"])

# Weight = number of seasons together
weighted_edges = (
    edges_df.groupby(["source", "target"])
    .size()
    .reset_index(name="weight")
)

print("\nNumber of raw season edges:", len(edges_df))
print("Number of unique weighted edges:", len(weighted_edges))

# -----------------------------
# 3) Build graph
# -----------------------------
G = nx.Graph()

# Add all contestants as nodes
for contestant in data["contestant_name"].unique():
    G.add_node(contestant)

# Add weighted edges
for _, row in weighted_edges.iterrows():
    G.add_edge(row["source"], row["target"], weight=row["weight"])

print("\nGraph summary:")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

# -----------------------------
# 4) Centrality measures
# -----------------------------
degree_centrality = nx.degree_centrality(G)
betweenness_centrality = nx.betweenness_centrality(G, weight=None, normalized=True)
pagerank = nx.pagerank(G, weight="weight")

# Appearance count per contestant
appearance_count = (
    data.groupby("contestant_name")["num_season"]
    .nunique()
    .rename("appearances")
)

# Degree in raw graph terms
degree_count = dict(G.degree())

# Combine into one table
results = pd.DataFrame({
    "contestant_name": list(G.nodes()),
    "degree": [degree_count[n] for n in G.nodes()],
    "degree_centrality": [degree_centrality[n] for n in G.nodes()],
    "betweenness_centrality": [betweenness_centrality[n] for n in G.nodes()],
    "pagerank": [pagerank[n] for n in G.nodes()]
})

results = results.merge(
    appearance_count.reset_index(),
    on="contestant_name",
    how="left"
)

# Sort by betweenness
results = results.sort_values(
    by=["betweenness_centrality", "degree", "pagerank"],
    ascending=False
).reset_index(drop=True)

print("\nTop 10 most important contestants by betweenness centrality:")
print(results.head(10))

# Save results
results.to_csv(os.path.join(data_dir, "survivor_network_centrality_results.csv"), index=False)
results.head(10).to_csv(os.path.join(data_dir, "top10_survivor_nodes.csv"), index=False)

# -----------------------------
# 5) Validation checks
# -----------------------------
print("\nValidation checks:")

dupes = df[["contestant_name", "num_season"]].duplicated().sum()
print("Duplicate contestant-season rows in original file:", dupes)

components = list(nx.connected_components(G))
component_sizes = sorted([len(c) for c in components], reverse=True)
print("Number of connected components:", len(components))
print("Largest component sizes:", component_sizes[:10])

multi_appearance = appearance_count[appearance_count > 1].sort_values(ascending=False)
print("\nContestants with multiple appearances (top 15):")
print(multi_appearance.head(15))

# -----------------------------
# 6) Bar chart of top 10 nodes
# -----------------------------
top10 = results.head(10).copy()

plt.figure(figsize=(12, 6))
plt.bar(top10["contestant_name"], top10["betweenness_centrality"])
plt.xticks(rotation=45, ha="right")
plt.ylabel("Betweenness Centrality")
plt.title("Top 10 Most Important Survivor Contestants")
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "top10_betweenness_bar_chart.png"), dpi=300)
plt.show()

# -----------------------------
# 7) Network visualization
# -----------------------------
top_nodes = results.sort_values(by="degree", ascending=False).head(50)["contestant_name"]
H = G.subgraph(top_nodes).copy()

node_sizes = [5000 * betweenness_centrality[n] + 100 for n in H.nodes()]

plt.figure(figsize=(14, 10))
pos = nx.spring_layout(H, seed=42, k=0.5)

nx.draw_networkx_nodes(H, pos, node_size=node_sizes, alpha=0.8)
nx.draw_networkx_edges(H, pos, alpha=0.3)
nx.draw_networkx_labels(H, pos, font_size=8)

plt.title("Survivor Contestant Network (Top 50 by Degree)")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "survivor_network_top50.png"), dpi=300)
plt.show()