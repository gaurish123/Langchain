import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
import streamlit as st
import time

#loading embedding model
st.title('FIRST DEMO')
os.environ['HF_TOKEN'] = os.getenv('HF_TOKEN')
embeddingModel = HuggingFaceEmbeddings(model = 'all-MiniLM-L6-v2')

GROQ_API_KEY = st.text_input('enter GROQ_API_KEY', type='password')
if GROQ_API_KEY:
    
    llmModel = ChatGroq(api_key=GROQ_API_KEY, model='llama-3.1-8b-instant')
    st.write('llm model initialized sucessfully')

    session_id = st.text_input('session_id', value='defaultID')
    if 'store' not in st.session_state:
        st.session_state.store={}
    uploaded_files = st.file_uploader("upload pdf file to process", type=['pdf'], accept_multiple_files=True)
    if uploaded_files:
        documents=[]
        for upload_file in uploaded_files:
            temppdf = f"./temp.pdf"
            with open(temppdf, mode='wb') as f:
                f.write(upload_file.getvalue())
                #f_name = upload_file.name

                loader = PyPDFLoader(temppdf)
                docs = loader.load()
                documents.extend(docs)
    #split and creat embedding in vector db
        textSplitter= RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        split_docs = textSplitter.split_documents(documents)
        vectorDB = Chroma.from_documents(split_docs, embeddingModel)
        retriver = vectorDB.as_retriever()
        message1 = """ 
                Assume you are AI Agent, ansrwe the questions based only on the context provided, if you dont know the
                answer, just say I dont know context: {context}
                  """
        prompt1 = ChatPromptTemplate.from_messages(
            [
                ("system",message1),
                MessagesPlaceholder('chat_history'),
                ("user","{input}")
            ]
        )
        ragchain1 = create_stuff_documents_chain(llmModel, prompt1)

        message2 = """ 
                    Assume you are AI agent, reformulate the user question based on past chat history, if there is no chat history
                    do not make any changes in question
                    """
        prompt2 = ChatPromptTemplate.from_messages(
            [
                ("system",message2),
                MessagesPlaceholder('chat_history'),
                ("user","{input}")

            ]
        )
        historyAwareRetriver = create_history_aware_retriever(llmModel, retriver, prompt2)
        finalRag = create_retrieval_chain(historyAwareRetriver,ragchain1)

        def get_session_history(session_id:str)->BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id] = ChatMessageHistory()
            return st.session_state.store[session_id]
        
        converstation_rag_chain = RunnableWithMessageHistory(finalRag, 
                                                            get_session_history, 
                                                            input_messages_key='input', 
                                                            output_messages_key='answer',history_messages_key='chat_history')
        user_input = st.text_input('enter your query')
        if user_input:
            session_history = get_session_history(session_id)
            response = converstation_rag_chain.invoke({'input':user_input}, config={"configurable":{'session_id':session_id}})

            st.write(response['answer'])
            st.write(get_session_history.messages)
            st.write(st.session_state.store[session_id])
            for i, doc in enumerate(response['context']):
                st.write(doc['page_content'])
                st.write('-------------------------------')




