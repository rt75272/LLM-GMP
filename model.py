"""LLM-GMP Model Definition.

Contains the core logic for the Large Language Model-Guided Message Passing algorithm 
over text-attributed graphs.

Usage: 
    Instantiate LLMGMPModel, run `run_message_passing`, and then call `classify_node`.
    Example:
        model = LLMGMPModel(batch_size=2, num_steps=1)
        model.run_message_passing(adj_list, node_contents)
        prediction = model.classify_node(node_id, available_classes)
"""
import numpy as np
from llm import mock_llm_call
from prompts import construct_aggregation_prompt, construct_classification_prompt

class LLMGMPModel:
    """LLM-Guided Message Passing Model.

    Encapsulates the state and methods required to perform iterative message passing and LLM Node Classification.
    """
    def __init__(self, batch_size=2, num_steps=1):
        """Initialize Model.
        
        Sets up the message passing parameters and internal state variables.
        
        Args:
            batch_size (int): Number of neighbors to process per LLM call batch.
            num_steps (int): The number of message passing iterations (T in the paper).
        
        Returns:
            None
        """
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.node_states = {} # Stores h_i^(t).
        self.original_texts = {} # Stores OriginalText(v_i).

    def run_message_passing(self, adj_list, node_contents):
        """Run Message Passing.
        
        Implements Algorithm 1: LLM-Guided Message Passing, updating the representations of all nodes iteratively.
        
        Args:
            adj_list (dict): A dictionary representing the adjacency list of the graph.
            node_contents (dict): Initial text content mapping of node IDs to texts.
        
        Returns:
            None.
        """
        # Initialization.
        for node_id, text in node_contents.items():
            self.original_texts[node_id] = text
            self.node_states[node_id] = text # h_i^(0).
        # Iterative Message Passing.
        for step in range(self.num_steps):
            new_states = {}
            for i in adj_list.keys():
                neighbors = adj_list[i]
                np.random.shuffle(neighbors) # ShuffleNeighbors(N(i)).
                batches = [neighbors[x:x+self.batch_size] for x in range(0, len(neighbors), self.batch_size)] # Partition into batches.
                current_h = self.node_states[i]
                for t, batch in enumerate(batches):
                    batch_texts = [self.node_states[neighbor_id] for neighbor_id in batch]
                    prompt = construct_aggregation_prompt(
                        current_h, 
                        self.original_texts[i], 
                        batch_texts, 
                        t + 1, 
                        len(batches)
                    )
                    # Update state iteratively within batches.
                    current_h = mock_llm_call(prompt)
                new_states[i] = current_h
            self.node_states = new_states

    def classify_node(self, node_id, available_classes):
        """Classify Node.

        Predicts the logical class based on a node's enriched representation using Section 3.2.2 techniques.
        
        Args:
            node_id (int): ID of the node to classify in `node_states`.
            available_classes (list): Choices mapping possible class options (e.g., ["sci.space", "rec.sport.hockey"]).
        
        Returns:
            str: The predicted class label derived from a mock LLM.
        """
        enriched_text = self.node_states[node_id]
        prompt = construct_classification_prompt(enriched_text, available_classes)
        return mock_llm_call(prompt)
