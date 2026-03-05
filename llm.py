"""LLM Integration Module.

Provides functions to interface with Large Language Models. Currently implements a mock interface.

Usage: 
    Import `mock_llm_call` to simulate LLM inference inside the model.
    Example:
        from llm import mock_llm_call
        response = mock_llm_call("Your prompt here")
"""
import re

def mock_llm_call(prompt):
    """Mock LLM Call.

    Simulates an LLM call (e.g., LLaMA-3.1 via Ollama) by returning a formatted string containing a truncated prompt.
    
    Args:
        prompt (str): The prompt string to send to the LLM.
   
    Returns:
        str: A simulated response representing the enriched document or prediction.
    """
    # In a real scenario, this would interface with the Ollama API.
    # To make the mock more interesting, extract the actual content rather than the prompt boilerplate.
    
    # Check if it's a classification prompt.
    if "predict the most likely topic" in prompt:
        match = re.search(r"Final Representation:\s*(.*?)(?=\n\s*Output:)", prompt, re.DOTALL)
        if match:
            text_to_classify = match.group(1).lower()
            science_keywords = ["black hole", "rocket", "quantum", "mars", "universe"]
            hockey_keywords = ["hockey", "nhl", "skating", "goalies", "sports"]
            
            if any(kw in text_to_classify for kw in science_keywords):
                return "sci.space"
            elif any(kw in text_to_classify for kw in hockey_keywords):
                return "rec.sport.hockey"
            return "unknown"

    # Try to find the document content if it's an aggregation prompt.
    if "Current Document Representation:" in prompt:
        match = re.search(r"Current Document Representation:\s*(.*?)(?=\n\s*Neighbor|\Z)", prompt, re.DOTALL)
        if match:
            doc_content = match.group(1).strip()
            # Truncate nicely but keep enough text for the classifier to work
            truncated = doc_content[:100] if len(doc_content) > 100 else doc_content
            return f"Enriched({truncated}...)"
    # Fallback to the beginning of the prompt if parsing failed.
    truncated_prompt = prompt[:50]
    return f"Simulated_Output_for({truncated_prompt}...)"

