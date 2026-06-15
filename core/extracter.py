from core.summaries import get_llm,ChatPromptTemplate,StrOutputParser,splitter_text
from langchain_core.runnables import RunnablePassthrough,RunnableLambda,RunnableSerializable

def get_title(transcription:str)->str:
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Based on the following transcription,generate a title max length is 8 characters.only return the title without any explanation."
            ),
            (
                'human',
                '{transcription}'
            )
        ]
    )
    parser = StrOutputParser()
    title_chain = prompt | llm | parser
    title = title_chain.invoke({'transcription':transcription[:2000]})
    return title

def get_chain(system_prompt:str)->RunnableSerializable:
    llm = get_llm()
    promp = ChatPromptTemplate.from_messages(
        [
            (
                'system',
                system_prompt
            ),
            (
                'human',
                '{text}'
            )
        ]
    )
    return (
        RunnablePassthrough()|
        RunnableLambda(lambda x:{'text':x})|
        promp|
        llm|
        StrOutputParser()
    ) 
    
def get_action_item(transcription:str)->str:
    chain = get_chain(
        "You are an expert meeting analyst. From the meeting transcript, "
        "extract all action items. For each provide:\n"
        "- Task description\n"
        "- Owner (who is responsible)\n"
        "- Deadline (if mentioned, else write 'Not specified')\n\n"
        "Format as a numbered list. If none found say 'No action items found.'"
    )
    chunk = splitter_text(transcription)
    all_results = []
    for chunke in chunk:
        res = chain.invoke(chunke)
        if 'No action items found.' not in res:
            all_results.append(res)
    if not all_results:
        return 'No action items found.'
    combined_results = '\n\n'.join(all_results)
    reducer_chain = get_chain(
        "Below are action items extracted from different parts of a meeting. "
        "Remove any duplicates and consolidate them into one clean numbered list."
    )
    return reducer_chain.invoke(combined_results)

def get_key_decision(transcription:str)->str:
    chain = get_chain(
        "You are an expert meeting analyst. From the meeting transcript, "
        "extract all key decisions made. Format as a numbered list. "
        "If none found say 'No key decisions found.'"
    )
    chunk = splitter_text(transcription)
    all_results = []
    for chunke in chunk:
        res = chain.invoke(chunke)
        if 'No key decisions found.' not in res:
            all_results.append(res)
    if not all_results:
        return 'No key decisions found.'
    combined_results = '\n\n'.join(all_results)
    reducer_chain = get_chain(
        "Below are key decisions extracted from different parts of a meeting. "
        "Remove any duplicates and consolidate them into one clean numbered list."
    )
    return reducer_chain.invoke(combined_results)

def get_question(transcription:str)->str:
    chain = get_chain(
        "From the meeting transcript, extract all unresolved questions "
        "or topics needing follow-up. Format as a numbered list. "
        "If none found say 'No open questions found.'"
    )
    chunk = splitter_text(transcription)
    all_results = []
    for chunke in chunk:
        res = chain.invoke(chunke)
        if 'No open questions found.' not in res:
            all_results.append(res)
    if not all_results:
        return 'No open questions found.'
    combined_results = '\n\n'.join(all_results)
    reducer_chain = get_chain(
        "Below are open questions extracted from different parts of a meeting. "
        "Remove any duplicates and consolidate them into one clean numbered list."
    )
    return reducer_chain.invoke(combined_results)