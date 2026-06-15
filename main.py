from dotenv import load_dotenv
from utils.audio_process import process_input
from core.transcribe import transcribe_all
from core.summaries import get_summary
from core.extracter import get_title,get_key_decision,get_action_item,get_question
from core.rag_engine import create_rag_chain,ask_question

load_dotenv()

def main_pipline(source:str,language:str='english')->dict:
    print("starting AI Video Assistant")
    chunk = process_input(source)
    transcript = transcribe_all(chunk,language)
    title = get_title(transcription=transcript)
    summary = get_summary(tranascript=transcript)
    action_item = get_action_item(transcription=transcript)
    key_decision = get_key_decision(transcription=transcript)
    question = get_question(transcription=transcript)
    rag_chain = create_rag_chain(transcript=transcript)
    result = {
        "title": title,
        "summary": summary,
        "action_item": action_item,
        "key_decision": key_decision,
        "question": question,
        "rag_chain": rag_chain
    }
    return result

if __name__ == "__main__":
    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hinglish): ").strip() or "english"
    result = main_pipline(source, language)
    print("\n" + "=" * 60)
    print(f"Title: {result['title']}\n")
    print(f"Summary: {result['summary']}\n")
    print(f"Action Items: {result['action_item']}\n")
    print(f"Key Decisions: {result['key_decision']}\n")
    print(f"Questions: {result['question']}\n")
    print("=" * 60)
    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    rag_chain = result['rag_chain']
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == 'exit':
            print("Exiting chat. Goodbye!")
            break
        if not result['question'] or user_input.lower() not in result['question'].lower():
            continue
        response = ask_question(rag_chain=rag_chain, question=user_input)
        print(f"AI: {response}\n")
        