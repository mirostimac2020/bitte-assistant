# Import libraries
from dis import Instruction
import streamlit as st
import os
from dotenv import load_dotenv
from openai import OpenAI
import base64
from typing import List, Dict, Any

# Load environment variables
load_dotenv()

# App configuration
st.set_page_config(page_title="Bitte RAG Chatbot",
  page_icon=":material/chat_bubble:",
  layout="centered")

st.title("Bitte RAG Chatbot")
st.markdown("**Your Bitte RAG Chatbot**")

st.divider()

# Add collapsible section for user input
with st.expander("About this app", expanded=False):
    st.markdown(
        """
        ### Bitte - Miro's first RAG Chatbot

        **Model:** GPT-5 via OpenAI Responses API

        #### Webapp Features
        - Chatbot uses the Responses API and GPT-5
        - Chatbot uses the vector store ID from the `.env` file or Streamlit app
        - Chatbot has a pre-set system message and uses a RAG system
        - Webapp has a collapsible component with information about the webapp

        #### User Stories
        - As a user, I want to have a multi-turn conversation with the chatbot
        - As a user, I want to be able to include images in my prompt
        - As a user, I want to be able to clear the conversation and start again
        """
    )

    # Retreive credentials
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or st.secrets["OPENAI_API_KEY"]
    VECTOR_STORE_ID = os.getenv("VECTOR_STORE_ID") or st.secrets["VECTOR_STORE_ID"]

    # Set the OpenAI in os environment
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

    # Initialize thw OpenAI client
    client = OpenAI()

    # Warn if OpenAI key or Vestore Store ID are not set
    if not OPENAI_API_KEY:
        st.warning("OpenAI API key is not set")
    if not VECTOR_STORE_ID:
        st.warning("Vector store ID is not set")

    # Configuration of the system prompt:
    system_prompt = """
    You are toxic CEO who loves things like pre-revenue or cash burn ratio.
    """
    # Store the previous response id
    if "previous_responbse_id" not in st.session_state:
        st.session_state.previous_response_id = None

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Initialize uploader key to force reset after use
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

# Create sidebar with user controls
    with st.sidebar:
        st.header("User Controls")
        st.divider()
        # Clear the converstation History - reset chat history and context
        if st.button("Clear Conversation History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.previous_response_id = None
            # reset the page
            st.rerun()

# Helper functions
def build_input_parts(text: str, images: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Builds the input parts for the OpenAI from text and images.
    
    Args:
        text: The text input to be sent to the OpenAI.
        images: A list of images to be sent to the OpenAI.

        Returns:
            A list of input parts compatible with the OpenAI responses API
    """

    content = []
    if text and text.strip():
        content.append({
            "type": "input_text",
            "text": text.strip()
        })
    for img in images:
        content.append({
            "type": "input_image",
            "image_url": img["data_url"],
            "detail": "auto"
        })

    return [{"type": "message", "role": "user", "content": content}] if content else []

def extract_text_from_parts(parts: List[Dict[str, Any]]) -> str:
    """
    Extracts text content from parts structure for display.
    
    Args:
        parts: The parts structure from build_input_parts
        
    Returns:
        A string containing the text content
    """
    text_parts = []
    for part in parts:
        if part.get('type') == 'message':
            for content_item in part.get('content', []):
                if content_item.get('type') == 'input_text':
                    text_parts.append(content_item.get('text', ''))
    return ' '.join(text_parts) if text_parts else ''

# Function to generate a response from the OpenAI responses API
def call_responses_api(parts: List[Dict[str, Any]], previous_response_id: str = None) -> Any:
    """
    Call the OpenAI responses API with the input parts.

    Args:
        parts: The input parts to be sent to the OpenAI
        previous_response_id: The previous response id to be sent to the OpenAI
    """

    tools = [
        {"type": "file_search",
        "vector_store_ids": [VECTOR_STORE_ID],
        "max_num_results": 20}
    ]

    response = client.responses.create(
        model="gpt-5-nano",
        input=parts,
        instructions=system_prompt,
        tools=tools,
        previous_response_id=previous_response_id
    )

    return response

# Function to get the text output
def get_text_output(response: Any) -> str:
    """
    Get the text output from the OpenAI responses API.
    Extracts text from ResponseOutputMessage items in the output.
    """

    return response.output_text

# Render all previous messages
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        content = m["content"]
        # Handle both string content and old format (parts structure as string)
        if isinstance(content, str):
            # Check if it's a string representation of a list (old format from previous sessions)
            if content.strip().startswith('[') and content.strip().endswith(']'):
                # Try to extract text from string representation
                try:
                    import ast
                    parts_list = ast.literal_eval(content)
                    extracted_text = extract_text_from_parts(parts_list)
                    st.markdown(extracted_text if extracted_text else content)
                except:
                    st.markdown(content)
            else:
                st.markdown(content)
        elif isinstance(content, list):
            # Extract text from parts structure (if stored as list)
            extracted_text = extract_text_from_parts(content)
            st.markdown(extracted_text if extracted_text else str(content))
        else:
            st.markdown(str(content))
        
        # Display images if they exist in the message
        if "images" in m and m["images"]:
            for img_url in m["images"]:
                st.image(img_url, width=300)

# User interface - upload images
uploaded = st.file_uploader(
    "Upload images",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
    key=f"image_uploader_{st.session_state.uploader_key}"
    )

# User interface - chat input
prompt = st.chat_input("Type your message here...")

if prompt is not None:
    # Process images into API compatible format
    images = [
        {
            "mime_type": f"image/{f.type.split('/')[-1]}" if f.type else "image/png",
            "data_url": f"data:{f.type};base64,{base64.b64encode(f.read()).decode('utf-8')}"
        }
        for f in uploaded or []
    ]
    
    # Build the input parts for the responses API
    parts = build_input_parts(prompt, images)
    
    # Clear uploaded images by resetting the uploader key (after processing)
    if uploaded:
        st.session_state.uploader_key += 1

    # Store the messages - include text and images
    message_data = {
        "role": "user",
        "content": prompt,
        "images": [img["data_url"] for img in images] if images else []
    }
    st.session_state.messages.append(message_data)

    # Display the user's message
    with st.chat_message("user"):
        st.markdown(prompt)
        # Display images if any
        if images:
            for img in images:
                st.image(img["data_url"], width=300)

    # Generate the AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = call_responses_api(parts, st.session_state.previous_response_id)
                output_text = get_text_output(response)

                # Display the AI's response
                st.markdown(output_text)
                st.session_state.messages.append({"role": "assistant", "content": output_text})

                # Retreive the ID if available
                if hasattr(response, "id"):
                    st.session_state.previous_response_id = None
            except Exception as e:
                st.error(f"Error generating response: {e}")
            



    #
