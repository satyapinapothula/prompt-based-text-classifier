import streamlit as st
from classifier import TextClassifier

st.set_page_config(
    page_title="Prompt-Based Text Classifier",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Prompt-Based Text Classifier")
st.write("Classify customer messages using an LLM-powered classification pipeline.")

st.divider()

message = st.text_area(
    "Enter a customer message",
    placeholder="Example: My credit card was charged twice for the same order.",
    height=150
)

if st.button("Classify Message", type="primary"):

    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        try:
            classifier = TextClassifier(use_mock=True)
            result = classifier.classify(message)

            st.success("Classification completed!")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Category", result["category"])

            with col2:
                st.metric("Confidence", f'{result["confidence"]:.0%}')

            st.subheader("Result")
            st.json(result)

        except Exception as e:
            st.error(f"Classification failed: {e}")
