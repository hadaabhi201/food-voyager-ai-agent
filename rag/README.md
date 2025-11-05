# Food-Voyager RAG

A modular Retrieval-Augmented Generation (RAG) pipeline for food reasoning tasks:
- **Meal planning**
- **Nutrition insights**
- **Recipe retrieval**
- **Cuisine classification**

---

## Project Structure
rag/
├── data_sources/ # Dataset loaders and manager
├── processors/ # Data cleaners and formatters
├── embeddings/ # Embedding + Chroma ingestion
├── chroma_db/ # Persistent vector database
└── setup_food_rag.py # Orchestrator script

## 🚀 Setup Instructions

### 1. Environment
```bash
pip install -r requirements.txt
```


### 2 Run Full Setup
```bash
python -m voyager.rag.setup_food_rag
```

