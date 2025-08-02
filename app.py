import streamlit as st
from search import search_issues

st.set_page_config(page_title="GitHub Issue Assistant", layout="wide")

st.title("🛠️ GitHub Issue Search Assistant")
st.write("Describe your bug or error to find similar past GitHub issues.")

query = st.text_area("🔍 Describe your problem here:", height=150)

if st.button("Find Similar Issues") and query.strip():
    with st.spinner("Searching similar issues..."):
        results = search_issues(query)
        for _, row in results.iterrows():
            st.markdown(f"### 🐛 {row['title']}")
            st.markdown(f"{row['body'][:500]}...")
            st.markdown("---")
