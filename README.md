# LangChain Newsletter Generator

AI-powered newsletter generator that researches topics and creates engaging newsletters using LangChain and Claude AI.

## Features

- **Smart Research**: Searches web for relevant articles using Google Serper API
- **AI Article Selection**: Uses Claude AI to pick the best 3 articles from search results
- **Content Extraction**: Extracts and processes content from selected URLs
- **Vector Search**: Uses FAISS and HuggingFace embeddings for semantic search
- **Newsletter Generation**: Creates personalized newsletters in "5-Bullet Friday" style

## Setup

1. **Clone and navigate**:
```bash
git clone <repository-url>
cd langchain-newsletter-generator
```

2. **Create virtual environment**:
```bash
python -m venv newsletterGen
source newsletterGen/bin/activate  # On Windows: newsletterGen\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Configure environment variables**:
Create `.env` file with:
```
ANTHROPIC_API_KEY=your_anthropic_key
SERPER_API_KEY=your_serper_key
```

## Usage

Run the Streamlit app:
```bash
streamlit run src/app.py
```

1. Enter your research topic
2. View the AI-generated newsletter and intermediate steps in expandable sections

## Tech Stack

- **Frontend**: Streamlit
- **AI Models**: Anthropic Claude (via LangChain)
- **Search**: Google Serper API
- **Embeddings**: HuggingFace sentence-transformers
- **Vector Store**: FAISS
- **Content Processing**: UnstructuredURLLoader, NLTK

## Project Structure

```
├── src/
│   ├── app.py          # Streamlit interface
│   └── helper.py       # Core AI functions
├── requirements.txt    # Dependencies
└── .env               # API keys (not in repo)
```