import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from google.generativeai.types.safety_types import HarmBlockThreshold, HarmCategory

# ── Load API Keys ─────────────────────────────────────────────────────────────
load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")
pinecone_key = os.getenv("PINECONE_API_KEY")
os.environ["PINECONE_API_KEY"] = pinecone_key
INDEX_NAME = "budget-rag-index"

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="📊 Budget RAG Chatbot", layout="centered")
st.title("📊 Indian Budget Chatbot")
st.markdown("Upload the Indian Budget PDF and ask any question about it.")

# ── PDF Upload ────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("📄 Upload Budget PDF", type="pdf")

if uploaded_file:
    # Save uploaded file temporarily
    tmp_path = r"C:\Users\satee\Downloads\RAG_PDF_PINECONE_STREAMLIT (1)\budget_speech.pdf"
    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner("🔄 Processing PDF... Please wait."):

        # Load PDF
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )
        texts = splitter.split_documents(documents)

        # Create embeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=gemini_key,
            task_type="retrieval_query"
        )

        # Store in Pinecone
        vectordb = PineconeVectorStore.from_documents(
            documents=texts,
            embedding=embeddings,
            index_name=INDEX_NAME
        )

    st.success(f"✅ PDF processed! {len(texts)} chunks stored in Pinecone.")

    # ── Gemini LLM ────────────────────────────────────────────────────────────
    safety_settings = {
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
    }

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=gemini_key,
        temperature=0.3,
        safety_settings=safety_settings
    )

    # ── Prompt ────────────────────────────────────────────────────────────────
    prompt_template = """
You are an expert assistant for Indian Budget documents.

Use ONLY the context below to answer the question.
If the answer is not in the context, say: "The answer is not available in the provided document."

Do NOT make up numbers, schemes, or policies.

Context:
{context}

Question:
{question}

Answer:
"""
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    # ── Retriever ─────────────────────────────────────────────────────────────
    retriever = MultiQueryRetriever.from_llm(
        retriever=vectordb.as_retriever(search_kwargs={"k": 5}),
        llm=llm
    )

    # ── QA Chain ──────────────────────────────────────────────────────────────
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt}
    )

    # ── User Input ────────────────────────────────────────────────────────────
    st.markdown("---")
    user_query = st.text_input("💬 Ask a question about the Budget:")

    if user_query:
        with st.spinner("🤔 Thinking..."):
            response = qa_chain.invoke({"query": user_query})

        st.markdown("### 📌 Answer:")
        st.write(response["result"])

        with st.expander("🔍 View Source Chunks"):
            for i, doc in enumerate(response["source_documents"]):
                st.markdown(f"**Chunk {i+1}:**")
                st.write(doc.page_content[:500])
                st.markdown("---")

else:
    st.info("👆 Please upload the Budget PDF to get started.")