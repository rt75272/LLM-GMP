"""Main Execution Script.

Entry point for running the LLM-Guided Message Passing (LLM-GMP) model with dummy graph data.

Usage: 
    Run `python main.py` in your terminal to see the execution output.
"""
from model import LLMGMPModel
from visualize import visualize_graph

def main():
    """Main Execution Function.
    
    Sets up a simple mock graph, initializes the model, runs message passing, and makes a node 
    classification prediction.
    
    Args:
        None.
    
    Returns:
        None.
    """
    # Example Usage.
    nodes = {
        0: "Article about black holes and event horizons.",
        1: "Discussion on rocket propulsion systems.",
        2: "The latest news in international hockey leagues.",
        3: "Quantum fluctuations in the early universe.",
        4: "Review of new Mars rover landing techniques.",
        5: "Highlights from the NHL playoffs.",
        6: "The physics of ice skating and friction dynamics.",
        7: "New equipment upgrades for professional goalies."
    }
    # Graph: Two main clusters (Space/Science vs. Hockey/Sports) with one bridge node.
    adj = {
        0: [1, 3], 
        1: [0, 4], 
        2: [5, 6, 7], 
        3: [0, 6],    # Bridge 3 <-> 6.
        4: [1], 
        5: [2], 
        6: [2, 3],    # Bridge 6 <-> 3.
        7: [2]
    }
    visualize_graph(adj, nodes, "Graph BEFORE Message Passing (Original Data)") # Show graph before training.
    model = LLMGMPModel(batch_size=1)
    model.run_message_passing(adj, nodes)
    visualize_graph(adj, model.node_states, "Graph AFTER Message Passing (Enriched Data)") # Show graph after training.

    print("\n--- Final Predictions ---")
    for node_id in sorted(nodes.keys()):
        prediction = model.classify_node(node_id, ["sci.space", "rec.sport.hockey"])
        print(f"Node {node_id}: {prediction}")

# The big red activation button.
if __name__ == "__main__":
    main()

