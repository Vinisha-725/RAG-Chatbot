# Company Policy Chatbot

A RAG-based chatbot that answers questions about company policies using PDF documents as the knowledge source.

## Features

- **PDF Document Processing**: Extracts text from PDF files using PyMuPDF
- **Intelligent Search**: Uses FAISS vector database with HuggingFace embeddings for semantic search
- **AI-Powered Answers**: Leverages Google Gemini (gemini-2.5-flash) for generating accurate responses
- **Source Attribution**: Provides page references for all answers
- **Context-Aware**: Only answers questions based on the provided PDF content

## Prerequisites

- Python 3.8 or higher
- Google API Key (for Gemini AI)

## Installation

1. Clone or download this repository

2. Create a virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
source venv/bin/activate  # On macOS/Linux
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Configuration

1. Create a `.env` file in the project root directory
2. Add your Google API key:
```
GOOGLE_API_KEY=your_api_key_here
```

To get a Google API key:
- Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
- Create a new API key
- Add it to your `.env` file

## Usage

1. Run the chatbot:
```bash
python policy_chatbot.py
```

2. When prompted, enter the path to your company policy PDF file (e.g., `Company_Policy.pdf`)

3. Ask questions about your company policies. Examples:
   - "What is the vacation policy?"
   - "How do I request sick leave?"
   - "What are the working hours?"

4. Type `exit` to quit the chatbot

## How It Works

1. **PDF Loading**: The script loads the PDF and extracts text from each page
2. **Text Splitting**: Text is split into chunks of 500 characters with 100-character overlap
3. **Embedding Generation**: Chunks are converted to vector embeddings using sentence-transformers
4. **Vector Database**: FAISS creates a searchable index of the embeddings
5. **Retrieval**: When you ask a question, the system finds the 3 most relevant chunks
6. **Answer Generation**: Gemini AI generates an answer based only on the retrieved context
7. **Source Citation**: The system displays which pages the information came from

## Dependencies

- langchain
- langchain-core
- langchain-community
- langchain-text-splitters
- langchain-huggingface
- langchain-google-genai
- faiss-cpu
- pymupdf
- python-dotenv
- sentence-transformers

## Notes

- The chatbot only answers questions based on the provided PDF content
- If information is not found in the PDF, it will respond: "I couldn't find that information in the uploaded PDF."
- The vector database is built in memory and is not persisted between runs
- Processing large PDFs may take some time during the initial embedding phase

## License

This project is provided as-is for educational and internal company use.
