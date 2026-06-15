from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


chroma_dir = 'chroma_db'
embedding_model = 'all-MiniLM-L6-v2'
collection_name = 'audio_collection'

def Embeddings():
    return HuggingFaceEmbeddings(
        model_name = embedding_model,
        model_kwargs = {'device':'cpu'}
    )
    
def create_vecter_database(transcripts:str)->Chroma:
    print("Building vector Store")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )
    embed_model = Embeddings()
    chunk = text_splitter.split_text(transcripts)
    doc = [
        Document(
            page_content=chunk,
            metadata={'chunk':i}
        )
        for i,chunk in enumerate(chunk)
    ]
    vecter_db = Chroma.from_documents(
        documents=doc,
        embedding=embed_model,
        persist_directory=chroma_dir,
        collection_name=collection_name
    )
    return vecter_db

def load_vecter_database()->Chroma:
    print('Loading Vecter Database')
    vecter_store = Chroma(
        collection_name=collection_name,
        embedding_function=Embeddings(),
        persist_directory=chroma_dir
    )
    return vecter_store

def get_retriever(vecter_store:Chroma,k:int=4)->Chroma:
    reteriver = vecter_store.as_retriever(
        search_type = 'similarity',
        search_kwargs = {'k':k}
    )
    return reteriver
