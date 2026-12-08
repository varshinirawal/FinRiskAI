import streamlit as st
from main import semantic_search, generate_answer, store

st.set_page_config(
    page_title="FinRiskAI",
    page_icon="🏦",
    layout="centered"
)

st.title("FinRiskAI")
st.caption("AI-powered banking risk and regulatory assistant")

inp = st.text_input("Enter your financial question:")

if st.button("Ask FinRiskAI"):
    if inp.strip():
        try:
            with st.spinner("Analyzing financial regulations..."):
                docs = semantic_search(inp, store)
                answer = generate_answer(inp, docs)

            st.subheader("FinRiskAI Response")
            st.markdown(answer or "No response generated. Please try again.")

            with st.expander("Retrieved source documents"):
                for i, doc in enumerate(docs, start=1):
                    st.markdown(f"**Source {i}**")
                    st.write(doc)
                    st.divider()

        except Exception as e:
            st.error(f"An error occurred: {e}")

    else:
        st.warning("Please enter a financial question.")