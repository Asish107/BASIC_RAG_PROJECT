# BASIC_RAG_PROJECT

Local RAG with Ollama and LangChain
This project is a simple, hands-on demonstration of a Retrieval-Augmented Generation (RAG) pipeline built entirely on your local machine. It uses a local Large Language Model (LLM) powered by Ollama to answer questions about a specific text file, ensuring the answers are grounded in the provided document and not the model's general knowledge.

This serves as a foundational example for building more complex question-answering systems on private or custom documents.

🚀 What it Does
The script performs the following actions:

Reads a local text file (my_document.txt).

Processes and Indexes the content into a searchable vector database (ChromaDB).

Answers Questions you ask about the document's content.

Refuses to Answer if the information is not present in the document, preventing the AI from "hallucinating" or making up facts.

🛠️ How it Works
The core of this project is the RAG pipeline, which combines the power of information retrieval with text generation. The Python script (basic_rag.py) orchestrates this process in several key steps:

1. Setup the AI Model
Tool: Ollama and langchain-ollama

Action: It initializes a local LLM (in this case, phi3) and the corresponding embedding model. The LLM is the "brain" that generates answers, and the embedding model is what turns text into numerical representations (vectors) for searching.

2. Load and Process the Document
Tools: TextLoader, RecursiveCharacterTextSplitter

Action: The script loads my_document.txt and splits it into smaller, semantically coherent chunks. This is crucial because LLMs have a limited context window, and feeding them only the most relevant small pieces of text is more efficient.

3. Create the Vector Database
Tool: ChromaDB

Action: Each text chunk is converted into a vector embedding (a "semantic fingerprint"). These vectors are then stored in a Chroma vector database. This database is highly optimized to find text chunks with similar meanings by comparing their vectors.

4. Define the RAG Chain
Tool: LangChain

Action: This is the "answering machine" logic. When a question is asked:

The question is converted into a vector.

ChromaDB retrieves the most relevant text chunks from the database by finding the vectors closest to the question's vector.

The retrieved chunks are augmented (added) to a prompt template along with the original question.

This complete prompt is sent to the local LLM, which generates a final answer based only on the provided context.

5. Ask Questions
Action: The script demonstrates the system's capability by asking two questions: one whose answer is in the text, and one whose answer is not, proving the system's ability to be both helpful and truthful.

⚙️ How to Run
Prerequisites
Python 3.8+

Ollama installed and running.

1. Clone the Repository
git clone <your-repo-url>
cd <your-repo-name>

2. Install Dependencies
Install the required Python libraries.

pip install langchain langchain-ollama langchain_community langchain_chroma langchain_text_splitters

3. Download an Ollama Model
Pull a model for Ollama to use. This project is configured for phi3.

ollama pull phi3

4. Create Your Document
Ensure you have a my_document.txt file in the same directory with the content you want to query.

5. Run the Script
Execute the Python script to start the question-answering process.

python basic_rag.py

You will see the script inspect the vector store and then output the answers to the hardcoded questions.
