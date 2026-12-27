import streamlit as st
import fitz
import torch

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer
from keybert import KeyBERT

st.set_page_config(
    page_title="Student Notes Summarizer",
    page_icon="📚",
    layout="wide"
)

@st.cache_resource
def load_models():

    device = 0 if torch.cuda.is_available() else -1

    model_name = "sshleifer/distilbart-cnn-12-6"

    # Load tokenizer from safe model revision
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision="refs/pr/29"
    )

    # Load SafeTensors model
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        revision="refs/pr/29",
        use_safetensors=True
    )

    # Create summarization pipeline
    ai_model = pipeline(
        "summarization",
        model=model,
        tokenizer=tokenizer,
        device=device
    )

    # Load keyword extraction model
    keyword_model = KeyBERT(
        model="all-MiniLM-L6-v2"
    )

    return ai_model, keyword_model


st.title("📚 Student Notes & Document Summarizer")

st.write(
    "Convert lengthy lecture notes into shorter, "
    "easy-to-understand study material using NLP."
)

st.divider()

st.subheader("1. Enter Your Study Material")

input_method = st.radio(
    "Choose your input method:",
    ["Paste Text", "Upload PDF"],
    horizontal=True
)

text = ""

if input_method == "Paste Text":
    text = st.text_area(
        "Paste your lecture notes:",
        height=250
    )

else:
    uploaded_file = st.file_uploader(
        "Upload your lecture notes PDF",
        type=["pdf"]
    )

    if uploaded_file:
        document = fitz.open(
            stream=uploaded_file.read(),
            filetype="pdf"
        )

        text = "".join(
            page.get_text() for page in document
        )

        st.success("PDF text extracted successfully!")

        with st.expander("Preview Extracted Text"):
            st.write(text[:2000])

st.divider()

if st.button("✨ Generate Summary", type="primary"):

    if len(text.split()) < 50:
        st.warning("Please enter at least 50 words.")

    else:
        try:
            with st.spinner("Loading AI models..."):
                ai_model, keyword_model = load_models()

            with st.spinner("Generating summaries..."):

                parser = PlaintextParser.from_string(
                    text,
                    Tokenizer("english")
                )

                text_rank = TextRankSummarizer()

                extractive_result = text_rank(
                    parser.document, 3
                )

                extractive_summary = " ".join(
                    str(sentence)
                    for sentence in extractive_result
                )

                abstractive_result = ai_model(
                    text[:3000],
                    max_length=100,
                    min_length=25,
                    do_sample=False
                )

                abstractive_summary = (
                    abstractive_result[0]["summary_text"]
                )

                keywords = keyword_model.extract_keywords(
                    text[:30000],
                    keyphrase_ngram_range=(1, 2),
                    stop_words="english",
                    top_n=10
                )

            st.success("Summaries generated successfully!")

            st.subheader("2. Extractive Summary")
            st.write(extractive_summary)

            st.subheader("3. Abstractive Summary")
            st.write(abstractive_summary)

            st.subheader("4. Important Keywords")

            for keyword, score in keywords:
                st.write(f"• {keyword} — {score:.3f}")

            st.subheader("5. Summary Statistics")

            col1, col2, col3 = st.columns(3)

            col1.metric("Original Words", len(text.split()))
            col2.metric(
                "Extractive Words",
                len(extractive_summary.split())
            )
            col3.metric(
                "Abstractive Words",
                len(abstractive_summary.split())
            )

        except Exception as error:
            st.error(f"Something went wrong: {error}")
