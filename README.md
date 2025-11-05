# Food-Voyager-MM: Multimodal Food Reasoning and Retrieval Agent

**Food-Voyager-MM** is a **LangGraph-based multimodal agent** that performs reasoning across both **text and images** to analyze food-related queries, retrieve factual knowledge, and generate structured, validated responses.  
It combines **visual understanding**, **retrieval-augmented generation (RAG)**, and **large language model reasoning** to deliver interpretable and context-aware outputs.

---

## Project Overview

This project unifies a **LangGraph reasoning agent** with a **modular Food RAG subsystem** to create an intelligent pipeline for culinary and nutritional understanding.  
The system can identify dishes from images, analyze ingredients, suggest recipes, and compute nutrition insights by grounding LLM reasoning in factual data.

**Food-Voyager-MM** demonstrates how multimodal reasoning can be applied to real-world domains through:  
- **Visual perception** for food and ingredient detection  
- **Knowledge retrieval** via Chroma vector databases  
- **Structured synthesis** through Pydantic-validated JSON outputs  
- **Multi-hop planning** managed by LangGraph nodes for step-by-step reasoning

It serves as both a **research project** and a **production-ready framework** for AI-driven food intelligence, supporting use cases in **recipe discovery**, **dietary recommendation**, and **nutritional analysis**.

## Tech Stack  

| Layer | Technology | Purpose |
|--------|-------------|----------|
| **Framework / Orchestration** | [LangGraph](https://github.com/langchain-ai/langgraph) | Graph-based workflow orchestration for reasoning nodes |
| **LLM Model** | [OpenAI GPT-4o](https://platform.openai.com/docs/models/gpt-4o) (via LangChain) | Core reasoning, planning, and synthesis |
| **Vector Database** | [Chroma](https://github.com/chroma-core/chroma) | Persistent vector storage and retrieval for food-related data |
| **Embedding Model** | Chroma’s built-in embedding function | Default embedding generator used for dataset ingestion and query similarity |
| **Image Model** | [Moondream](https://huggingface.co/moondream) | Visual reasoning and food image understanding |
| **Schema Validation** | [Pydantic v2](https://docs.pydantic.dev/) | Structured validation for reasoning and retrieval outputs |
| **Knowledge Retrieval (RAG)** | Chroma-based retriever | Factual grounding of food, nutrition, and cuisine knowledge |
| **RAG Data Sources** | **USDA FoodData Central**, **Kaggle Recipe Dataset**, **Global Cuisine Dataset** | Provide structured domain knowledge for ingestion and retrieval |
| **Logging & Config** | [colorlog](https://pypi.org/project/colorlog/), [python-dotenv](https://pypi.org/project/python-dotenv/) | Config management and structured logging across modules |


## Quick Start / Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/food-voyager-mm.git
cd food-voyager-mm
```

### 2. Create and Activate Virtual Environment
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup the Food RAG Database
```bash
python -m rag.setup_food_rag
```

### 5. Run the Multimodal Agent
```bash
python -m voyager.app
```


## Configuration

Configuration settings can be customized in:
```
utils/config.py
```

### Key Parameters

| Parameter | Description |
|------------|-------------|
| `MOON_DREAM_API_KEY` | API key for Moondream model (image understanding) |
| `GITHUB_TOKEN` | Token for accessing GitHub Models inference API |
| `SERPAPI_API_KEY` | Key for SerpAPI (Google Search retrieval) |
| `HF_TOKEN` | Hugging Face access token for model downloads |

---

### Environment Setup

Copy the example environment file to create your working `.env` file:

#### **Linux / macOS**
```bash
cp .env.example .env
```

#### **Windows (Command Prompt)**
```cmd
copy .env.example .env
```

#### **Windows (PowerShell)**
```powershell
Copy-Item .env.example .env
```

Then open `.env` and update your keys as shown below:

```bash
# MOON dream api key
MOON_DREAM_API_KEY=

# GitHub Token for inference provider
GITHUB_TOKEN=

# for SerpAPI
SERPAPI_API_KEY=

# Hugging Face API Key
HF_TOKEN=
```

These values are automatically loaded at runtime using `python-dotenv`.

## Usage

Once the environment is set up, you can interact with **Food-Voyager-MM** using the command-line interface defined in `voyager/app.py`.  
The agent supports both **custom** and **test** modes and can handle image-only, text-only, or multimodal reasoning flows.

### 1. Run Predefined Test Flow
This mode automatically runs a built-in test scenario using a sample food image and multiple reasoning steps.

```bash
python -m voyager.app --mode test
```

The agent will:
1. Analyze the sample image (`voyager/images/pizza.jpg`)  
2. Ask follow-up questions (calories, cooking time, and origin)  
3. Log all reasoning steps and print final aggregated answers at the end  

---

### 2. Run in Custom Mode
You can provide your own image, question, or follow-up list to perform multimodal reasoning.

#### Example 1: **Image + Question**
```bash
python -m voyager.app --image voyager/images/pizza.jpg --question "How many calories does this pizza have?"
```
Runs full multimodal reasoning using both image and text.

#### Example 2: **Text-Only Question**
```bash
python -m voyager.app --question "Give me a simple tofu stir fry recipe."
```
Runs pure text reasoning using LLM without any image input.

#### Example 3: **Image-Only Input**
```bash
python -m voyager.app --image voyager/images/breakfast.jpg
```
Performs automatic food recognition and ingredient description.

#### Example 4: **Follow-Up Questions (with Image Context)**
```bash
python -m voyager.app --image voyager/images/pizza.jpg --followups "How many calories?" "Where is it from?"
```
Continues reasoning on the same image context with multiple follow-up questions.

Each run maintains a **session context** so the agent can remember earlier steps in the same conversation.

---

## Features

- **Multimodal reasoning:** Understands both images and text to deliver accurate, contextual responses.
- **Retrieval-Augmented Generation (RAG):** Leverages Chroma vector database for grounded factual retrievals.
- **LangGraph orchestration:** Manages multi-hop reasoning with structured node-based workflows.
- **Image understanding with Moondream:** Extracts visual features, ingredients, and context from food images.
- **Structured synthesis:** Uses Pydantic models to ensure consistent, validated JSON outputs.
- **Configurable pipeline:** Modular architecture allows independent tuning of RAG, planner, and synthesizer nodes.
- **Test coverage:** Unit tests for RAG ingestion, retrieval nodes, and reasoning flows ensure reliability.
- **CLI-based agent interface:** Simple command-line interface (`python -m voyager.app`) to test or run custom queries.

---

## Testing

Run the test suite using:
```bash
pytest
```

This validates:
- Chroma database setup and ingestion correctness.
- Node-level behavior in LangGraph (planner, retriever, synthesizer).
- Classification accuracy in `reasoning/question_classifier.py`.
- Image analysis logic in `nodes/image_analyzer.py`.

## Graph Visualization

Food-Voyager-MM uses a graph-based reasoning pipeline defined with LangGraph, where each node represents a reasoning or retrieval step.
You can visualize the entire workflow using the built-in Mermaid renderer in LangGraph.

Generate the Graph Diagram

Run the following command to generate the pipeline flowchart:
```bash
python -m voyager.render_graph
```
This will produce an image file:
```bash
voyager/tmp/food_voyager_flow.png
```
