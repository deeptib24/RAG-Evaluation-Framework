# RAG Evaluation & Optimization Framework

An end-to-end Retrieval-Augmented Generation (RAG) evaluation framework designed to benchmark and optimize document question-answering systems. The project supports automated experimentation across multiple chunking strategies and evaluates retrieval and generation quality using quantitative metrics.

---

## Overview

This project enables systematic evaluation of RAG pipelines by comparing different retrieval configurations and measuring their impact on answer quality.

The framework:

- Processes PDF documents
- Generates semantic embeddings
- Stores vectors in ChromaDB
- Retrieves relevant context
- Generates answers using Gemini
- Evaluates answer quality using multiple metrics
- Compares experiment configurations
- Visualizes results through an interactive Streamlit dashboard

---

## Architecture

![Architecture](assets/architecture.png)

The framework follows a complete RAG workflow:

PDF → Chunking → Embeddings → ChromaDB → Retrieval → Gemini → Evaluation → Dashboard

---

## Features

### Document Processing

- PDF ingestion
- Text extraction
- Configurable chunking pipeline

### Vector Search

- SentenceTransformer embeddings
- ChromaDB vector storage
- Semantic similarity retrieval

### Answer Generation

- Gemini 2.5 Flash integration
- Context-aware response generation

### Evaluation Framework

- Automated experiment runner
- Retrieval quality evaluation
- Generation quality evaluation
- Experiment comparison

### Analytics Dashboard

- Experiment ranking
- Best configuration selection
- Metric comparison
- Question-level analysis
- Performance visualization

---

## Evaluation Metrics

### Cosine Similarity

Measures semantic similarity between generated and expected answers.

### ROUGE-L

Measures textual overlap between generated and expected answers.

### Context Precision

Measures the proportion of retrieved chunks containing relevant information.

### Context Recall

Measures how much expected information is covered by retrieved context.

---

## Experiment Parameters

The framework supports experimentation with:

- Chunk Size
- Chunk Overlap
- Top-K Retrieval

Example:

| Experiment | Chunk Size | Chunk Overlap |
|------------|------------|--------------|
| chunk_200 | 200 | 50 |
| chunk_500 | 500 | 100 |
| chunk_1000 | 1000 | 200 |

---

## Dashboard

### Dashboard Overview

![Dashboard Overview](assets/dashboard.png)

The dashboard provides:

- Experiment comparison
- Best configuration selection
- Summary metrics
- Performance tracking

---

### Question-Level Analysis

![Question Analysis](assets/question_analysis.png)

Question-wise evaluation includes:

- Cosine Similarity
- Context Precision
- Context Recall

---

### Experiment Comparison

![Experiment Comparison](assets/charts.png)

Compare different retrieval configurations using:

- Overall Score
- Generation Time
- Retrieval Performance

---

## Project Structure

```text
backend/
├── api/
├── evaluations/
├── experiments/
├── services/
├── uploads/

frontend/
├── dashboard.py

assets/
├── architecture.png
├── dashboard.png
├── question_analysis.png
├── charts.png
```

---

## Technologies Used

- Python
- Streamlit
- ChromaDB
- SentenceTransformers
- Gemini API
- Pandas
- Plotly

---

## Results

The framework automatically:

- Runs experiments
- Stores results as JSON
- Computes evaluation metrics
- Selects the best-performing configuration
- Generates visual analytics

---

## Future Improvements

- Maximum Marginal Relevance (MMR) Retrieval
- Hybrid Search (BM25 + Vector Search)
- Multi-LLM Evaluation
- RAGAS Integration
- Advanced Retrieval Metrics
- Larger Evaluation Datasets

---

## Author

Deepti Bhardwaj  
IIT Delhi