import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from document_loader import create_vectorstore
from functools import lru_cache




def create_prompt():
    template = (
        "Answer the question based only on the following context:\n\n"
        "{context}\n\n"
        "Question: {question}\n"
    )
    return ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])


def main(folder_path:str):
    load_dotenv()
    groq_api_key = os.getenv('GROQ_API_KEY')

    vector_store = create_vectorstore(folder_path)
    retriever = vector_store.as_retriever(search_kwargs={"k": 1})

    prompt = create_prompt()

    model = ChatGroq(
        temperature=0,
        groq_api_key=groq_api_key,
        model_name="llama-3.1-8b-instant"
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )

    result = chain.invoke("tell me about 5th question")
    print(result)

if __name__ == "__main__":
    main(r'Agents\data')
