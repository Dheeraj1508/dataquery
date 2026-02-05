import os
import streamlit as st
from dotenv import load_dotenv
from llm import create_llm_chat
import duckdb
import pandas as pd
from schema import build_dataset_schema, schema_to_text
from data_loader import load_excel
from llm import create_llm_chat
from tools import ToolExecutor
load_dotenv()

st.set_page_config(
    page_title="Data Assistant",
    page_icon="📊",
    layout="wide"
)


def initialize_session_state():
    if "df" not in st.session_state:
        st.session_state.df = None
    if "uploaded_file" not in st.session_state:
        st.session_state.uploaded_file = None
    if "conversation" not in st.session_state:
        st.session_state.conversation = []
    if "conn" not in st.session_state:
        st.session_state.conn = None
    if "dataset_schema" not in st.session_state:
        st.session_state.dataset_schema = None
    if "file_source" not in st.session_state:
        st.session_state.file_source = None
    if "data_loaded" not in st.session_state:
        st.session_state.data_loaded = False
    if "llm_chat" not in st.session_state:
        st.session_state.llm_chat = None
    if "debug_mode" not in st.session_state:
        st.session_state.debug_mode = True
        
def load_data(file_source):
    
    try:
    
        df = load_excel(file_source)
        st.session_state.dataset_schema = build_dataset_schema(df)
        
        conn = duckdb.connect(":memory:")
        conn.register("data", df)
        
        tool_executor = ToolExecutor(df, conn)
        st.session_state.tool_executor = tool_executor

        st.session_state.conn = conn
        st.session_state.data_loaded = True
        st.session_state.df = df
        st.session_state.llm_chat = None
        st.session_state.conversation = []
        
        return True, None
    
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return False, str(e)
    
def get_llm_chat():
    if st.session_state.llm_chat is None:
        api_key = os.getenv("OPENAI_API_KEY","")
        if not api_key:
            st.error("OpenAI API key not found. Please set the OPENAI_API_KEY environment variable.")
            return None
        model = st.session_state.get("model", os.getenv("OPENAI_MODEL", "gpt-5.2"))
        temperature = st.session_state.get("temperature", float(os.getenv("OPENAI_TEMPERATURE", "0.1")))
        st.session_state.llm_chat = create_llm_chat(
            api_key=api_key,
            tool_executor=st.session_state.tool_executor,
            model_name=model,
            temperature=temperature
        )
    return st.session_state.llm_chat


def render_sidebar():
    
    with st.sidebar:
        st.sidebar.title("Data Assistant")
        st.sidebar.markdown(
            """
            This application allows you to upload an Excel file and interactively query the data using natural language.
            """
        )
        st.sidebar.markdown("---")
        st.sidebar.markdown("### Upload Excel File")
        env_file_path = os.getenv("EXCEL_FILE_PATH","")

        uploaded_file = st.sidebar.file_uploader("Choose an Excel file", type=["xlsx", "xls"])
        
        if env_file_path and not uploaded_file:
            if st.button("Select Configured Excel File"):
                st.session_state.file_source = env_file_path
        
        if uploaded_file:
            st.session_state.file_source = uploaded_file
            
        if st.button("Load Data",type="primary"):
            if st.session_state.file_source:
                with st.spinner("Loading data..."):
                    success, error = load_data(st.session_state.file_source)
                    if success:
                        st.success("Data loaded successfully!")
                    else:
                        st.error(f"Error loading data: {error}")
            else:
                st.warning("Please upload an Excel file or set a valid EXCEL_FILE_PATH in the .env file.")
        
        if st.session_state.data_loaded:
           with st.expander("View Schema"):
                schema_text = schema_to_text(st.session_state.dataset_schema)
                st.text(schema_text)
               
def render_chat() :
    st.header("Chat with your Data")
    st.markdown("Ask questions about your dataset and get instant answers!")
    
    #display previous messages
    for message in st.session_state.conversation:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
    if prompt := st.chat_input("Type your question here...", key="user_input"):
        st.session_state.conversation.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
            
        llm_chat = get_llm_chat()
            
        if llm_chat is None:
            st.error("Failed to initialize LLM chat. Please check your API key.")
            return
        
        with st.chat_message("assistant"):
            tool_calls_display = []
            response_placeholder = st.empty()
            with st.spinner("Generating response..."):
                final_response = ""
                all_tool_calls = []
                
                for response in llm_chat.chat(prompt):
                    if response["type"] == "tool_call":
                        all_tool_calls.append(response["data"])
                        
                        # Show tool call in debug mode
                        if st.session_state.debug_mode:
                            tc = response["data"]
                            with st.expander(f"🔧 {tc['function_name']}", expanded=False):
                                if tc.get("arguments"):
                                    if "query" in tc["arguments"]:
                                        st.code(tc["arguments"]["query"], language="sql")
                                    else:
                                        st.json(tc["arguments"])
                                
                                # Show result summary
                                result = tc.get("result", {})
                                if "error" in result and result["error"]:
                                    st.error(result["error"])
                                elif "row_count" in result:
                                    st.info(f"Returned {result['row_count']} rows")
                    
                    elif response["type"] == "assistant":
                        final_response = response["data"]["content"]
                
                # Display final response
                response_placeholder.write(final_response, unsafe_allow_html=True)
        
        # Store message with tool calls
        st.session_state.conversation.append({
            "role": "assistant",
            "content": final_response,
            "tool_calls": all_tool_calls
        })
        
        
    
    
    
    
def render_intial_ui():
    st.title("Data Assistant")
    st.markdown(
        """
        Welcome to the Data Assistant! Please upload an Excel file using the sidebar to get started.
        """
    ) 
        
def main():
    """Main application entry point."""
    initialize_session_state()
    render_sidebar()
    if st.session_state.data_loaded:
        render_chat()
    else:
        render_intial_ui()
    


if __name__ == "__main__":
    main()