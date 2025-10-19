import os
from dotenv import find_dotenv, load_dotenv
import streamlit as st
import nltk
import ssl

# Fix SSL certificate issue for NLTK downloads
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download required NLTK data
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.chat_models import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  
from langchain_anthropic import ChatAnthropic
import json
import requests
from langchain.document_loaders import UnstructuredURLLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_huggingface import HuggingFaceEmbeddings

SERPERAPI_API_KEY = os.environ.get("SERPERAPI_API_KEY")

load_dotenv(find_dotenv())

#invoke serp request to get the list of relevent articles
def search_serp(query):
    search = GoogleSerperAPIWrapper(k=5 , type ="search" )
    response_json = search.results(query)
    
    print("Response ==========> ", response_json)
    return response_json

# llm to choose the best article from the result and return urls
def pick_best_article_urls(response_json, query):
    response_str = json.dumps(response_json)
    #create llm to choose best urls
    llm = ChatAnthropic(model="claude-3-haiku-20240307", temperature=0.7)
    template = """
    You are a world class journalist, researcher, tech, software engineer, Developer and online course creator
    You are amazing at finding the most interesting and relevent useful articles in certain topics
    
    QUERY RESPONSE: {response_str}
    
    Above is the list of search results for the query {query}
    
    Choose the best 3 articles from the list and return ONLY an array of the urls without any explanation.
    Do not return anything else - 
    return only an array of the URLs.
    Also make sure  that the articles are recent and not too old.
    If the file fails or the URL is invalid, show www.google.com   
    """
    prompt_template = PromptTemplate(
        input_variables=["response_str", "query"],
        template=template
    )
    article_chooser_chain = LLMChain(llm=llm, prompt=prompt_template, verbose = True)
    urls = article_chooser_chain.run(response_str=response_str, query=query)
    
    url_list =json.loads(urls)
    print("URLS ==========> ", url_list)
    return url_list
# Get content from each articles from the url and make summaries
def extract_content_from_urls(urls):
    loader = UnstructuredURLLoader(urls=urls)
    data = loader.load()
    text_splitter = CharacterTextSplitter(separator='\n', 
                                          chunk_size=1000,
                                          chunk_overlap=200,
                                          length_function=len )
    
    docs = text_splitter.split_documents(data)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(docs, embeddings)
    return db

#Summarize the articles
def summarizer(db, query, k= 4):
    docs = db.similarity_search(query, k=k)
    docs_page_content = " ".join([d.page_content for d in docs])
    llm = ChatAnthropic(model="claude-3-haiku-20240307", temperature=0.7)
    
    template = """
        {docs}
        You are a world class journalist, researcher, newsletter and blog writer
        You will summarize the text above in order to create a newsletter around topic {query}
        This newsletter is going to be sent as an email. Thr format is going to be like 
        Radhika's "5-Bullet Friday newsletter
        
        
        Please follow all of the following guidelines:
        1/ Make sure content is engaging
        2/ Make sure that the content is not too long, should be the size of a nice newsletter.
        3/ The content should address the {query} topic very well
        4/ The content needs to be good and informative
        5/ The content should be easy to read, understand and digest
        6/ The content should give valuable insights and actionable advise to the readers
        
        Summary:
        """
    
    prompt_template = PromptTemplate(
        input_variables =["docs", "query"],
        template = template)
    
    summarizer_chain = LLMChain(llm=llm, prompt=prompt_template, verbose = True)    
    
    response = summarizer_chain.run(docs=docs_page_content, query=query)
    
    return response.replace("\n","")

def generate_newsletter(summaries, query):
    summaries_str = str(summaries)
    llm = ChatAnthropic(model="claude-3-haiku-20240307", temperature=0.7)
    template = """
    You are a world class journalist, researcher, newsletter and blog writer
    You will use the text above as context about {query}
    to write an excellent newsletter to be sent to subscribers about {query}

    This newsletter is going to be sent as an email. Thr format is going to be like 
    Radhika's "5-Bullet Friday newsletter

    Make sure to write it informally - no "Dear" or any other formalities. Start the letter with
    'Hi All!
        Here is your weekly dose of the Geopolitical Newsletter, a list of what I find interesting and worth exploring 
    
    Make sure to also write a backstory about the topic - make it personal, 
    engaging and going into the meat of the newsletter
    
    Please follow all of the following guidelines:
        1/ Make sure content is engaging
        2/ Make sure that the content is not too long, should be the size of a nice newsletter.
        3/ The content should address the {query} topic very well
        4/ The content needs to be good and informative
        5/ The content should be easy to read, understand and digest
        6/ The content should give valuable insights and actionable advise to the readers
        
    If there are books, or products involved, make sure to add amazon links to the products.
    
    As a signoff, write a clever quote related to learning, general wisdom, living a good life.
    Be creative
    
    Sign off with "Rado
    - Learner forever"
    
    Newsletter. ---->
    """
    prompt_template = PromptTemplate(
        input_variables =["summaries_str", "query"],
        template = template)    
    
    news_letter_chain = LLMChain(llm=llm, prompt=prompt_template, verbose = True)
    news_letter = news_letter_chain.run(summaries_str=summaries_str, query=query)
    return news_letter