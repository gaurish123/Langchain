import streamlit as st
from langchain_classic.document_loaders import YoutubeLoader, UnstructuredURLLoader
import validators
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
import os
from dotenv import load_dotenv
load_dotenv()


repo_id="google/gemma-2-9b-it"


st.set_page_config(page_title = 'You Tube Video Summarizer', layout = 'wide')
st.title('You Tube Video Summarizer')
st.subheader('demo app')


with st.sidebar:
    HF_TOKEN = st.text_input(label = 'Enter HF token', value='', type='password')
    submit = st.button('Submit')

if submit:
    if HF_TOKEN and HF_TOKEN.strip():
        #st.session_state.llmModel = ChatGroq(model = 'llama-3.1-8b-instant', api_key = GROQ_API_KEY)
        llm = HuggingFaceEndpoint(
                                    repo_id=repo_id,
                                    temperature=0.6,
                                    max_new_tokens=1000,
                                    huggingfacehub_api_token=HF_TOKEN,
                                )
        llmModel = ChatHuggingFace(llm=llm)
        if llmModel not in st.session_state:
            st.session_state.llmModel = llmModel
        if st.session_state.llmModel:
            st.sidebar.success('model loaded successfully')
        else:
            st.sidebar.error('please enter correct groq key')
    else:
        st.sidebar.warning('please enter HF TOKEN')


message = """ summarize the content below under 2000 words, give proper title and summarize with bullet points in the language mentioned below
content : {text}, language : {language}
"""
prompt = PromptTemplate(template = message, input_variables = ['text', 'language'])

generic_url = st.text_input('Please enter valid youtube or some website url')
if st.button('Generate Summary'):
    if not generic_url or not validators.url(generic_url):
        st.warning('please enter correct url')
    else:
        if 'youtube' in generic_url:
            loader = YoutubeLoader.from_youtube_url(generic_url)
        else:
            loader = UnstructuredURLLoader(urls = [generic_url])
        with st.spinner("waiting...."):
            docs = loader.load()
            summarizer = load_summarize_chain(st.session_state.llmModel, chain_type='stuff', prompt = prompt)
            #summmary = summarizer.run(docs)
            summmary = summarizer.invoke({'input_documents': docs, 'language': 'Hindi'})
            #st.write(summmary['output_text'])
            st.success(summmary['output_text'])
    
