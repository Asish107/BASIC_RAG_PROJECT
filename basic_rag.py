import os
# NEW, CORRECTED WAY
from langchain_ollama.llms import OllamaLLM  # Corrected import
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate

# --- 1. SETUP THE MODEL AND EMBEDDINGS ---
# Initialize the Ollama LLM with the corrected class name
llm = OllamaLLM(model="phi3") # Corrected initialization

# Initialize the Ollama Embeddings, specifying the model to use for creating vectors
embeddings = OllamaEmbeddings(model="phi3")

# --- 2. LOAD AND PROCESS THE DOCUMENT ---
# Load the text document from the local file
loader = TextLoader("my_document.txt")
docs = loader.load()

# Split the document into smaller chunks for processing
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
split_docs = text_splitter.split_documents(docs)

# --- 3. CREATE THE VECTOR STORE (DATABASE) ---
# Create a Chroma vector store from the split documents and embeddings
# This will create embeddings for each chunk and store them.
vectorstore = Chroma.from_documents(documents=split_docs, embedding=embeddings)

# --- 4. DEFINE THE RAG CHAIN ---
# Create a prompt template that instructs the LLM on how to use the context
prompt = PromptTemplate(
    template="""
    Answer the user's question based only on the following context.
    If the answer is not in the context, say you don't know.

    Context:
    {context}

    Question:
    {input}
    """,
    input_variables=["context", "input"],
)

# Create a chain to combine the retrieved documents into a single string
document_chain = create_stuff_documents_chain(llm, prompt)

# Create a retriever from our vector store to fetch relevant documents
retriever = vectorstore.as_retriever()

# Create the final retrieval chain that combines the retriever and the document chain
retrieval_chain = create_retrieval_chain(retriever, document_chain)
# --- ADD THIS SECTION TO INSPECT THE DATABASE ---
print("\n--- Inspecting the Vector Store ---")

# Correctly include BOTH 'documents' and 'embeddings'
retrieved_data = vectorstore.get(include=['documents', 'embeddings'])

# Let's see how many items are in our database
item_count = len(retrieved_data["ids"])
print(f"There are {item_count} document chunks in the vector store.")

# Let's print the content and the embedding of the first chunk
if item_count > 0:
    print("\nContent of the first document chunk:")
    first_document_content = retrieved_data["documents"][0]
    print(first_document_content)

    print("\nEmbedding of the first document chunk (first 10 values):")
    first_embedding = retrieved_data["embeddings"][0]
    print(first_embedding[:10]) # Print just the first 10 numbers to keep it short

# --- END OF INSPECTION SECTION ---


# --- 5. ASK A QUESTION ---
# Now you can invoke the chain with a question

question = "What is Buffalo famous for inventing?"
response = retrieval_chain.invoke({"input": question})

print("Question:", question)
print("Answer:", response["answer"])
print("-" * 20)

question_2 = "Who is the current mayor of Buffalo?"
response_2 = retrieval_chain.invoke({"input": question_2})

print("Question:", question_2)
print("Answer:", response_2["answer"])