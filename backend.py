import streamlit as st
from pymongo import MongoClient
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

def get_vectore_store():
    # connect to mongodb
    client = MongoClient(MONGO_URI)
    collection= client[DB_NAME][COLLECTION_NAME]

    #define embeddings
    embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    vector_store=MongoDBAtlasVectorSearch(collection=collection, embedding=embeddings, index=ATLAS_VECTOR_SEARCH)
    return vector_store

# save text to mongodb vector store
def ingest_text(text_content):
    vector_store=get_vectore_store()
    # a doc in mongodb is json that can be inputted into db?
    doc=Document(text_content)
    vector_store.add_documents([doc])
    return True

def get_rag_response(query):
    vector_store=get_vectore_store()
    llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    # retrieval for context
    # document for reference? count = 3, knn=3
    retriever=vector_store.as_retriever(search_kwargs={"k":3})

    docs = retriever.invoke(query)

    context_text = "\n\n".join([doc.page_content for doc in docs])

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Use the following context to answer:\n\n{context}"),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": query})
    return {
        "answer": answer, 
        "sources": docs
    }



def get_vectors_for_visualisation(query):
    vector_store=get_vectore_store()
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


