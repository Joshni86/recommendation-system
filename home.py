import streamlit as st
import backend as rag
st.title("Recommendation system with RAG")
st.subheader("put some header and design")
st.divider()

# upload context that goes into mongodb (knowledge base)
with st.sidebar:
    st.subheader("Upload Context")
    user_text = st.text_area("Enter text to ingest into the knowledge base", height=150)
    if st.button("Upload to MongoDB"):
        if user_text:
            with st.spinner("Processing..."):
                rag.ingest_text(user_text)
                st.success("Uploaded!!") 
        else:
            st.error("Please enter some text to upload.")

st.header("Ask questions based to the chat")

# initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# display the chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# user input
prompt=st.chat_input("Ask any questions to the chat")
if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # generate RAG response
    with st.chat_message("ROBOT"):
        with st.spinner("Thinking..."):
            response=rag.get_rag_response(prompt)
            answer=response["answer"]
            sources=response["sources"]
            st.markdown(answer)
            with st.expander("View Sources"):
                for i, source in enumerate(sources):
                    st.markdown(f"{i+1}. {source.page_content}")

    st.session_state.messages.append({"role": "robot", "content": answer})