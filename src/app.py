"""app.py - Streamlit front end for DocQA. Run from the project root:
    streamlit run src/app.py
"""

import streamlit as st

from rag import NOT_FOUND_MESSAGE, answer

st.title("DocQA")
st.caption("Ask questions about the document. Answers come only from its text.")

# Streamlit re-runs this whole file on every interaction. `question` stays empty
# until the user types something, so the block below only runs once they do.
question = st.text_input("Ask any question about the document")

if question:
    with st.spinner("Searching and thinking..."):
        result = answer(question)

    st.write(result["answer"])

    # Retrieval always returns chunks, even for a refusal, so showing them
    # would be misleading. Only show sources for real answers.
    if result["answer"].strip() != NOT_FOUND_MESSAGE:
        with st.expander("Sources"):
            for src in result["sources"]:
                st.write(f"**{src['file']}**, page {src['page']}: {src['preview']}")