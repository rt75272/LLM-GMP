"""Graph Visualization Utility.

Contains a function to visualize the graph structure and node content before and 
after message passing.

Usage:
    Import `visualize_graph` to create visualizations of the graph.
    Example:
        from visualize import visualize_graph
        visualize_graph(adj_list, node_contents, "Graph Title")
"""
import matplotlib.pyplot as plt
import networkx as nx

def visualize_graph(adj, nodes, title):
    """Plots a simple graph of the nodes and their text data.
    
    Args:
        adj (dict): Adjacency list representing the graph structure.
        nodes (dict): Mapping of node IDs to their text content.
        title (str): Title for the plot.
        
    Returns:
        None.
    """
    G = nx.Graph()
    for node, text in nodes.items():
        # Truncate text for display.
        if len(text) > 30:
            display_text = text[:30] + "..."
        else:
            display_text = text
        G.add_node(node, label=f"Node {node}\\n{display_text}")
    for src, neighbors in adj.items():
        for dst in neighbors:
            G.add_edge(src, dst)
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, seed=42)
    labels = nx.get_node_attributes(G, 'label')
    nx.draw(G, pos, with_labels=True, labels=labels, node_color='skyblue', 
            node_size=3000, font_size=8, font_weight='bold', edge_color='gray')
    plt.title(title)
    plt.show()
