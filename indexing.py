from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from filereader import read_multiple_pdfs

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

DOCS_PATH = [
    "pdf/climate_change.pdf",
    "pdf/global_warming.pdf"
]

docs = read_multiple_pdfs(DOCS_PATH)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_splits = text_splitter.split_documents(docs)

print(f"split document into {len(all_splits)} chunks")

vector_store = InMemoryVectorStore(embeddings)
vector_store.add_documents(documents=all_splits)
print(f"Indexed {len(all_splits)} chunks")