import streamlit as st
import backend as rag
st.title("Chatty Chatty with RAG")
st.subheader("Content moderation is vital for social media and great efforts are being done to make it automated")
st.divider()

# upload context that goes into mongodb (knowledge base)
with st.sidebar:
    st.subheader("Upload Context")
    user_text = st.text_area("Enter text to ingest into the knowledge base", height=150)
    uploaded_files=st.file_uploader("Upload PDF files",type=["pdf"],accept_multiple_files=True)
    
    if st.button("Upload to MongoDB"):
        text = (user_text or "").strip()
        files = uploaded_files or []
        if not text and not files:
            st.error("Please enter some text or atleast one pdf to upload.")
        else:
            with st.spinner("Processing..."):
                if text:
                    rag.ingest_text(text, source="manual")
                for pdf in files:
                    rag.ingest_pdf(pdf.read(),filename=pdf.name)
                st.success("Uploaded!!") 
       

st.header("Ask questions based to the chat")

# initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# display the chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# user input
prompt=st.chat_input("Ask any questions to the  about Automated Content Moderation")
if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    chat_history = st.session_state.messages[:-1]

    # generate RAG response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response=rag.get_rag_response(prompt, chat_history=chat_history)
            answer=response["answer"]
            sources=response["sources"]
            st.markdown(answer)
            with st.expander("View Sources"):
                for i, source in enumerate(sources):
                    st.markdown(f"{i+1}. {source.page_content}")

    st.session_state.messages.append({"role": "assistant", "content": answer})