# 📊 Indian Budget RAG Chatbot

A **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload any Indian Budget PDF and ask questions about it — powered by **Google Gemini** and **Pinecone**.

---

## 🚀 Demo

> Upload the Budget PDF → Ask a question → Get a grounded, factual answer with source snippets.

---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
PyPDFLoader ──► RecursiveCharacterTextSplitter (chunks)
                        │
                        ▼
            GoogleGenerativeAIEmbeddings (embedding-001)
                        │
                        ▼
                 Pinecone Vector Store
                        │
                  User Question
                        │
                        ▼
            MultiQueryRetriever (Top-5 chunks)
                        │
                        ▼
          Gemini 2.0 Flash  +  Custom Prompt
                        │
                        ▼
                   Final Answer
```

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| LLM | Google Gemini 2.0 Flash |
| Embeddings | Google Generative AI `embedding-001` |
| Vector Store | Pinecone |
| RAG Framework | LangChain |
| Retriever | MultiQueryRetriever |
| UI | Streamlit |

---

## 📂 Project Structure

```
rag-budget-chatbot/
│
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── .env.example        # API key template (rename to .env)
├── .gitignore          # Files excluded from Git
└── README.md           # Project documentation
```

---

## ⚙️ Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/rag-budget-chatbot.git
cd rag-budget-chatbot
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API keys
```bash
cp .env.example .env
```
Edit `.env` and add your real keys:
```
GEMINI_API_KEY=your_gemini_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
```

> Get your keys:
> - Gemini: https://aistudio.google.com/app/apikey
> - Pinecone: https://app.pinecone.io/

### 5. Run the app
```bash
streamlit run app.py
```

---

## 🔑 Key Concepts

### RAG (Retrieval-Augmented Generation)
Instead of relying on the LLM's training data, RAG fetches relevant chunks from your own document and feeds them to the model — giving **accurate, document-grounded answers**.

### MultiQueryRetriever
Generates multiple variations of the user's question to retrieve a wider, more relevant set of document chunks — improving answer quality.

### Pinecone
A managed vector database that stores document embeddings and enables fast semantic similarity search.

---

## 📌 Example Questions to Try

- *What is the fiscal deficit for 2024-25?*
- *What are the employment linked incentive schemes announced?*
- *How much was allocated for agriculture?*
- *What changes were made to capital gains tax?*
- *What is the PM Internship Scheme?*

---

## 🙌 Acknowledgements

- [LangChain](https://www.langchain.com/)
- [Google Gemini](https://deepmind.google/technologies/gemini/)
- [Pinecone](https://www.pinecone.io/)
- [Streamlit](https://streamlit.io/)
