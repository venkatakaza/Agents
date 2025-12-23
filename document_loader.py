import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from functools import lru_cache


def load_documents_from_folder(folder_path):
    docs = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(folder_path, filename)
            loader = PyPDFLoader(file_path)
            docs.extend(loader.load())
    return docs

def split_documents(docs, chunk_size=1000, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return text_splitter.split_documents(docs)

def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])

@lru_cache(maxsize=1)
def create_vectorstore(folder_path:str):

    docs = load_documents_from_folder(folder_path)
    all_splits = split_documents(docs)

    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = InMemoryVectorStore(embedding=embedding_model)
    vector_store.add_documents(documents=all_splits)
    return vector_store


if __name__=='__main__':
    load_dotenv()
    create_vectorstore(r'Agents\data')