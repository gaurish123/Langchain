from langchain_classic.agents.types import AGENT_TYPE
import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.tools import WikipediaQueryRun, ArxivQueryRun,DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain.agents import create_agent
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
import os
from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain.tools import tool

st.title("LangChain - Chat with search")
wiki_wrapper = WikipediaAPIWrapper(top_k_results=4,doc_content_chars_max=1000)
wiki_tool = WikipediaQueryRun(api_wrapper = wiki_wrapper)

arxiv_wrapper = ArxivAPIWrapper(top_k_results=4,doc_content_chars_max=1000)
arxiv_tool = ArxivQueryRun(api_wrapper = arxiv_wrapper)

search_tool = DuckDuckGoSearchRun()

@tool
def get_weather(city:str)->str:
    """ return weather of given city"""
    return f"weather of {city} is sunny"

st.sidebar.title("Settings")
api_key = st.sidebar.text_input('enter groq api key', value='', type = 'password')
if not api_key:
    st.stop()
else:
    st.session_state.api_key = api_key

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role":"assistant","content":"Hi I am a chatbot, how can I help you"}
    ]
for msg in st.session_state.messages:
    st.chat_message(msg['role']).write(msg['content'])

prompt = st.chat_input(placeholder = "what is machine learning")

st.session_state.llmModel = ChatGroq(model = "qwen/qwen3-32b", api_key = st.session_state.api_key)
tools = [wiki_tool, arxiv_tool, search_tool, get_weather]

agent = create_agent(model = st.session_state.llmModel, tools=tools)

if prompt:
    st.session_state.messages.append({"role":"user","content":prompt})
    st.chat_message("user").write(prompt)

    
    with st.chat_message("assistant"):
        #st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
        #config = {"callbacks" : [st_cb]}
        #response = agent.invoke({"messages":st.session_state.messages}, RunnableConfig(callbacks = [st_cb]))
        response = agent.invoke({"messages":st.session_state.messages})
        agent_response = response["messages"][-1].content
        st.session_state.messages.append({"role":"assistant","content":agent_response})
        st.write(agent_response)


