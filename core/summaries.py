from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser 
load_dotenv()

def get_llm():
    return ChatMistralAI(
        model = 'mistral-medium-3-5',
        temperature=0.3
    )
    
def splitter_text(tranascript:str)->list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 3000,
        chunk_overlap = 300
    )
    chunk = splitter.split_text(tranascript)
    return chunk

def get_summary(tranascript:str)->str:
    llm = get_llm()
    chunks = splitter_text(tranascript)
    summary_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Summarize these portion into a Metting transcript consistatly."
            ),
            (
                "human",
                "{text}"
            )
        ]
    )
    parser = StrOutputParser()
    summary_chain = summary_prompt | llm | parser
    summary = [
        summary_chain.invoke({"text":chunk}) for chunk in chunks
    ]
    main_prompt = ChatPromptTemplate.from_messages(
        [
            (
                'system',
                "You are an expert meeting summarizer. Combine these partial summaries into one final professional meeting summary in bullet points.",
            ),
            (
                'human',
                "{summaries}"
            )
        ]
    )
    sum_sammary = "\n\n".join(summary)
    final_summary_chain = main_prompt | llm | parser
    final_summary = final_summary_chain.invoke({'summaries':sum_sammary.strip()})
    return final_summary

