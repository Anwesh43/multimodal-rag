from llama_index.core import SimpleDirectoryReader 
from llama_index.multi_modal_llms.openai import OpenAIMultiModal 
from llama_index.core.indices import MultiModalVectorStoreIndex 
import os 
from dotenv import load_dotenv 

load_dotenv()

class MultiModalRagService:
    def __init__(self, directory):
        self.llm = OpenAIMultiModal(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"], max_new_tokens = 1500)
        self.documents = SimpleDirectoryReader(directory).load_data()
    
    def createQueryEngine(self):
        self.index = MultiModalVectorStoreIndex.from_documents(self.documents)
        self.query_engine = self.index.as_query_engine(llm = self.llm)
    
    def query(self, queryStr : str):
        response = self.query_engine.query(queryStr)
        return str(response)
    
print("Setting up multimodal rag")
multiModalRag = MultiModalRagService("images")
print("Creating query engine")
multiModalRag.createQueryEngine()
print(multiModalRag.query("summarize details of invoice"))