import streamlit as st
from rag import answer_question, load_index

st.set_page_config(page_title="CDC Vaccine QA", layout="wide")
st.title("CDC Vaccine Information QA (RAG)")

if "index_loaded" not in st.session_state:
    with st.spinner("Loading index..."):
        load_index()
    st.session_state.index_loaded = True

st.markdown("Ask questions about CDC vaccine information. This system retrieves relevant excerpts and generates grounded answers.")

question = st.text_input("Enter your question:", placeholder="e.g., What are the side effects of the flu vaccine?")
top_k = st.slider("Number of excerpts to retrieve:", min_value=2, max_value=8, value=4)

if st.button("Submit", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching and generating answer..."):
            result = answer_question(question, top_k)

        if result["type"] == "refusal":
            st.error("**Request Declined**")
            st.warning(result["answer"])
        else:
            st.success("**Answer**")
            st.markdown(result["answer"])

            if "retrieved_chunks" in result:
                st.markdown("---")
                st.subheader("Retrieved CDC Excerpts")
                for chunk in result["retrieved_chunks"]:
                    with st.expander(f"📄 {chunk['source']} | Chunk {chunk['chunk_id']} (score: {chunk['score']:.3f})"):
                        st.text(chunk["text"])
