# LLM-GMP: Zero-Shot Graph Learning with Large Language Models

*The idea and information for this project are taken from the paper: [Islam and Serra - 2025 - LLM-GMP: Large Language Model-Based Message Passing](Islam%20and%20Serra%20-%202025%20-%20LLM-GMP_%20Large%20Language%20Model-Based%20Message%20Passin.pdf).*

## Overview

**LLM-GMP** (Large Language Model-Based Message Passing) is a novel framework that enables zero-shot learning on graph-structured data by combining the strengths of Large Language Models (LLMs) and Graph Neural Networks (GNNs).

Traditional GNNs excel at processing relational data but require supervised training and struggle to generalize to new tasks. LLMs offer strong zero-shot reasoning but face challenges with graph data due to context window limitations and hallucination risks. LLM-GMP bridges this gap by simulating GNN message passing directly within the language domain.

## Key Innovation

Instead of exchanging numerical embeddings, nodes exchange **task-aware textual messages**, enabling semantic graph reasoning without labeled training data.

### Core Methodology

- **Batch-wise Aggregation**: Node neighborhoods are partitioned into manageable batches to respect LLM context limits
- **Iterative Refinement**: For each batch, the LLM generates semantically enriched versions of documents using node text, current state, and neighbor information
- **Zero-Shot Classification**: Final enriched representations are classified without any prior training on labeled data

## Performance

Preliminary results on benchmark datasets:
- **8 Newsgroups (8NG)**: 76.06% accuracy
- **R8**: 79.17% accuracy

While not yet matching fully supervised GCNs, LLM-GMP demonstrates strong performance in completely unsupervised settings, making it suitable for label-scarce scenarios.

## Use Cases

- Graph classification with limited labeled data
- Domain-specific text classification on document networks
- Zero-shot learning on document graphs

## Running the Example Mock Simulation

To see a simulated demonstration of the LLM-GMP process using mock data, you can run the provided `main.py` script:

```bash
python main.py
```

### Understanding the Graphs

Upon running the script, `matplotlib` will generate two consecutive network graphs:

1. **Graph BEFORE Message Passing (Original Data)**: 
   - **Nodes** represent the individual documents in the dataset.
   - **Labels** show the initial, raw text data of each document (truncated for readability).
   - **Edges** (connecting lines) represent the neighbor relationships between documents in the graph.

2. **Graph AFTER Message Passing (Enriched Data)**: 
   - *This graph will appear after you close the first window.*
   - **Labels** now show `Enriched(...)` text. This reflects the simulated LLM output after it has iteratively observed both the node's own content and the content of its connected neighbors, simulating "message passing" strictly through language.

### Understanding the Terminal Results

Once you close the second graph, the mock LLM evaluates the final *enriched* representation of every node and attempts a zero-shot classification. Your terminal will display a list of final predictions:

```text
--- Final Predictions ---
Node 0: sci.space
Node 1: sci.space
...
```

The model automatically categorizes nodes into predefined classes (like `sci.space` or `rec.sport.hockey`) based entirely on the aggregated textual features of each node and its surrounding neighbors without requiring any supervised tuning.