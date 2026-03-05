"""Prompts Generator.

Contains utility functions to construct prompts for document aggregation and node classification.

Usage: 
    Import `construct_aggregation_prompt` and `construct_classification_prompt` to create prompts for LLM calls in the model.
    Example:
        from prompts import construct_aggregation_prompt, construct_classification_prompt
        agg_prompt = construct_aggregation_prompt(current_state, original_text, batch_texts, batch_id, total_batches)
        cls_prompt = construct_classification_prompt(enriched_text, available_classes)
"""

def construct_aggregation_prompt(current_state, original_text, batch_texts, batch_id, total_batches):
    """Construct Aggregation Prompt.
    
    Constructs the prompt as defined in Section 3.2.1 of the paper, combining a node's content with its neighbors.
    
    Args:
        current_state (str): The current representation of the target document.
        original_text (str): The original text of the target document.
        batch_texts (list): List of neighbor documents in the current batch.
        batch_id (int): The current batch index.
        total_batches (int): Total number of batches.
    
    Returns:
        str: The formatted prompt string for aggregation.
    """
    neighbor_str = "\n".join([f"Neighbor: {txt}" for txt in batch_texts])
    prompt = f"""
    Task: Enhance the representation of the target document using its own content and its neighbors' content.
    Batch Information: Processing batch #{batch_id} out of {total_batches}.
    Original Document: {original_text}
    Current Document Representation: {current_state}
    Neighbor Documents in this batch: {neighbor_str}
    Output: Return a semantically enriched version of the document.
    """
    return prompt

def construct_classification_prompt(enriched_text, available_classes):
    """Construct Classification Prompt.

    Constructs the prompt as defined in Section 3.2.2 of the paper for predicting a node's class.
    
    Args:
        enriched_text (str): The final, semantically enriched representation of the document.
        available_classes (list): The available class labels to predict from.
    
    Returns:
        str: The formatted prompt string for classification.
    """
    prompt = f"""
    Task: Based on the enriched representation, predict the most likely topic.
    Available Classes: {available_classes}
    Final Representation: {enriched_text}
    Output: Return only the predicted class label.
    """
    return prompt
