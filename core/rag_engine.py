from core.summaries import get_llm
from core.vecter_database import create_vecter_database, get_retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableSerializable
from langchain_core.output_parsers import StrOutputParser
from operator import itemgetter

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

def create_rag_chain(transcript:str)->RunnableSerializable:
    parser = StrOutputParser()
    llm = get_llm()
    vector_database = create_vecter_database(transcripts=transcript)
    retriever = get_retriever(vecter_store=vector_database)
    prompt  = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert meeting assistant. Answer the user's question 
                based ONLY on the meeting transcript context provided below.

                If the answer is not found in the context, say: 
                "I could not find this information in the meeting transcript."

                Always be concise and precise. If quoting someone, mention it clearly.

                Context from meeting transcript:
                {context}"""
            ),
            (
                'human',
                '{question}'
            )
        ]
    )
    rag_chain = (
        {
            'context':itemgetter("question") | retriever | RunnableLambda(format_docs),
            'question': itemgetter("question")
        }
        | prompt|
        llm| parser
    )
    return rag_chain

def load_rag_chain()->RunnableSerializable:
    parser = StrOutputParser()
    llm = get_llm()
    vector_database = create_vecter_database()
    retriever = get_retriever(vector_database)
    prompt  = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert meeting assistant. Answer the user's question 
                based ONLY on the meeting transcript context provided below.

                If the answer is not found in the context, say: 
                "I could not find this information in the meeting transcript."

                Always be concise and precise. If quoting someone, mention it clearly.

                Context from meeting transcript:
                {context}"""
            ),
            (
                'human',
                '{question}'
            )
        ]
    )
    rag_chain = (
        {
            'context':itemgetter("question") | retriever | RunnableLambda(format_docs),
            'question': itemgetter("question")
        }
        | prompt|
        llm| parser
    )
    return rag_chain

def ask_question(rag_chain, question):
    print(f"Question: {question}")
    answer = rag_chain.invoke({'question':question})
    print(f"Answer: {answer}")
    return answer