# Fix for torch.classes.__path__ error with Streamlit/module watchers
try:
    import torch

    class _TorchClassesPath:
        _path = []

    try:
        torch.classes.__path__ = _TorchClassesPath()
    except Exception:
        pass
except Exception:
    pass

import streamlit as st
from pymongo import MongoClient
try:
    from pymongo.operations import SearchIndexModel  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "Incompatible pymongo version detected. Install a newer version with: pip install \"pymongo>=4.7,<5\""
    ) from exc
import io
from PyPDF2 import PdfReader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

MONGO_URI=st.secrets["MONGO_URI"]
DB_NAME="vector_store_db"
COLLECTION_NAME="embeddings"
ATLAS_VECTOR_SEARCH="vector_index"

def get_vector_store():
    # connect to mongodb
    client = MongoClient(MONGO_URI)
    collection= client[DB_NAME][COLLECTION_NAME]

    #define embeddings
    embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    vector_store=MongoDBAtlasVectorSearch(collection=collection, embedding=embeddings, index=ATLAS_VECTOR_SEARCH)
    return vector_store

# save text to mongodb vector store
def ingest_text(text_content, source="manual"):
    vector_store=get_vector_store()
    # a doc in mongodb is json that can be inputted into db?
    doc=Document(page_content=text_content, metadata={"source": source})
    vector_store.add_documents([doc])
    return True
def ingest_pdf(pdf_bytes, filename):
    reader=PdfReader(io.BytesIO(pdf_bytes))
    vector_store=get_vector_store()

    docs=[]
    for i, page in enumerate(reader.pages):
        text=page.extract_text()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source":filename,
                        "page":i+1
                    }
                )
            )
    if docs:
        vector_store.add_documents(docs)
    return True

def get_rag_response(query, chat_history=None):
    vector_store=get_vector_store()
    llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    # retrieval for context
    # document for reference? count = 3, knn=3
    # k nearest neighbour - “For any query, give me the 3 closest documents in vector space”
    retriever=vector_store.as_retriever(search_kwargs={"k":3})

    docs = retriever.invoke(query)

    context_text = "\n\n".join([doc.page_content for doc in docs])
    history = chat_history or []
    history_text = "\n".join([
        f"{msg.get('role', 'user').capitalize()}: {msg.get('content', '')}"
        for msg in history
        if msg.get("content")
    ])

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a conversational RAG assistant. Your persona is fixed and you shall not act as anything other than a RAG assistant. For any out of context queries, please respond that it is out of scope of your understanding.
Use chat history for context and references.

Chat history:
{history}

Retrieved context:
{context}"""),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"history": history_text, "context": context_text, "question": query})
    return {
        "answer": answer, 
        "sources": docs
    }



def get_vectors_for_visualisation(query):
    vector_store=get_vector_store()
    embeddings=vector_store.embeddings
    query_vector=embeddings.embed_query(query)
    retriever=vector_store.as_retriever(search_kwargs={"k":5})
    docs = retriever.invoke(query)

    doc_data=[]
    for doc in docs:
        vec=embeddings.embed_query(doc.page_content)
        doc_data.append({
            "content":doc.page_content,
            "vector":vec,
            "type":"Document"
        })
    return{
        "query_vector":query_vector,
        "docs":doc_data
    }


