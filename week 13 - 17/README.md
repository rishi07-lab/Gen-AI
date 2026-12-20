# Course Material RAG Lab

A beginner-friendly Python project for five RAG laboratory experiments.

## 1. Folder structure

```text
course_rag_lab/
|
|-- main.py
|-- requirements.txt
|-- README.md
|-- data/
|   |-- rag_basics.txt
|   |-- information_retrieval.txt
|   |-- transformers.txt
|
|-- chroma_db/          (created automatically)
```

## 2. Open in VS Code

1. Install Python 3.10 or newer.
2. Open this folder in VS Code.
3. Open Terminal > New Terminal.
4. Create a virtual environment:

   Windows:
   `python -m venv venv`
   `venv\Scripts\activate`

   macOS/Linux:
   `python3 -m venv venv`
   `source venv/bin/activate`

5. Install packages:

   `pip install -r requirements.txt`

6. Run:

   `python main.py`

The sentence-transformer model is downloaded the first time it runs.

## 3. MongoDB setup

Experiment 2 stores chunks in MongoDB.

Install and start MongoDB Community Server on your computer. The default connection is:

`mongodb://localhost:27017/`

If MongoDB uses another address, set the `MONGO_URI` environment variable before running the program.

## 4. Run the five experiments

Choose an option from the menu:

- Option 1: Compare Sentence Transformers, TF-IDF and BM25.
- Option 2: Clean, chunk and store course documents in MongoDB.
- Option 3: Create a Chroma index and measure recall and latency.
- Option 4: Compare chunk sizes and k using Hit Rate@K and MRR.
- Option 5: Start the RAG API.

## 5. Test the RAG API

Option 5 starts the API at:

`http://127.0.0.1:8000`

Open:

`http://127.0.0.1:8000/docs`

Select POST `/ask`, click "Try it out", and enter:

```json
{
  "question": "What is retrieval augmented generation?",
  "k": 3
}
```

### Optional: use Ollama for answer generation

The RAG endpoint tries to use Ollama at `http://localhost:11434`.
Install Ollama, start it, and download a model, for example:

`ollama pull llama3.2`

If Ollama is not running, the endpoint returns the retrieved course text instead of generating an answer. This fallback avoids inventing an answer.

## 6. Add your own course material

Place plain text `.txt` files inside the `data` folder. You can use lecture notes converted to text.

For meaningful evaluation, edit `EVALUATION_SET` in `main.py`:
- Write questions that students may ask.
- Add the filename containing the correct answer to `relevant_sources`.

## Important notes

- The sample dataset is small and is only for learning.
- HNSW recall on a small dataset may be 1.0. Use a larger collection to observe meaningful recall/latency differences.
- Hit Rate@K and MRR are only meaningful when the evaluation queries and relevant source labels are correct.
- The example RAG endpoint rebuilds embeddings from the text files when a question is asked. This keeps the code easy to understand. For a larger project, load the saved Chroma index instead.
