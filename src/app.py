import streamlit as st
from helper import *


def main():
    
    st.set_page_config(page_title="Researcher...", page_icon=":parrot:", layout="wide")
    st.header("Generte a newsletter :parrot:")
    query = st.text_input("Enter your research topic")
    
    if query:
        print(query)
        with st.spinner("Searching for articles..."):
            search_results = search_serp(query)
            urls = pick_best_article_urls(response_json=search_results , query= query)
            data = extract_content_from_urls(urls=urls)
            summaries = summarizer(db=data, query=query)
            newsletter_thread = generate_newsletter(summaries, query)
            
            with st.expander("Search Results:"):
                st.info(search_results)
            with st.expander("Best URLs:"):
                st.info(urls)
            with st.expander("Extracted Data:"):
                # iterating through data in FAISS db and return the similarity search
                data_raw = " ".join(d.page_content for d in data.similarity_search(query, k=4))
                st.info(data_raw)
            with st.expander("Summaries:"):
                st.info(summaries)
            with st.expander("Newsletter:"):
                st.info(newsletter_thread)
            
            
    
    # query = "Langchain"
    # resp = search_serp(query)
    # urls = pick_best_article_urls(resp, query)
    # data = extract_content_from_urls(urls=urls)
    # summaries = summarizer(db=data, query=query)
    # newsletter = generate_newsletter(summaries, query)
    # print(newsletter)
    
    
if __name__ == "__main__":
    main()