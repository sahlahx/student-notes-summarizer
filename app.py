# PAGE SETTINGS
st.set_page_config(
    page_title="Student Notes Summarizer",
    page_icon="📚",
    layout="wide"
)

# LOAD MODELS
@st.cache_resource
def load_models():

    device = 0 if torch.cuda.is_available() else -1

    ai_model = pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6",
        device=device
    )

    keyword_model = KeyBERT(
        model="all-MiniLM-L6-v2"
    )

    return ai_model, keyword_model


# WEBSITE DESIGN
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
        height=250,
        placeholder="Enter your lecture notes here..."
    )

else:

    uploaded_file = st.file_uploader(
        "Upload your lecture notes PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        document = fitz.open(
            stream=uploaded_file.read(),
            filetype="pdf"
        )

        for page in document:
            text += page.get_text()

        st.success("PDF uploaded and text extracted!")

        st.write("Total Pages:", len(document))

        with st.expander("Preview Extracted Text"):
            st.write(text[:2000])

st.divider()

# SUMMARY SETTINGS
st.subheader("2. Generate Your Summary")

if st.button("✨ Generate Summary", type="primary"):

    if len(text.split()) < 50:

        st.warning(
            "Please provide at least 50 words of study material."
        )

    else:

        try:

            with st.spinner("Loading NLP models..."):

                ai_model, keyword_model = load_models()

            with st.spinner("Generating summaries..."):

                # EXTRACTIVE SUMMARY
                parser = PlaintextParser.from_string(
                    text,
                    Tokenizer("english")
                )

                text_rank = TextRankSummarizer()

                extractive_result = text_rank(
                    parser.document,
                    3
                )

                extractive_summary = " ".join(
                    str(sentence)
                    for sentence in extractive_result
                )

                # ABSTRACTIVE SUMMARY
                ai_result = ai_model(
                    text[:3000],
                    max_length=100,
                    min_length=25,
                    do_sample=False
                )

                abstractive_summary = ai_result[0]["summary_text"]

                # KEYWORD EXTRACTION
                keywords = keyword_model.extract_keywords(
                    text[:30000],
                    keyphrase_ngram_range=(1, 2),
                    stop_words="english",
                    top_n=10
                )

            # DISPLAY RESULTS
            st.success("Summaries generated successfully!")

            st.divider()

            st.subheader("3. Extractive Summary")

            st.write(extractive_summary)

            st.subheader("4. Abstractive Summary")

            st.write(abstractive_summary)

            st.subheader("5. Important Keywords")

            for keyword, score in keywords:
                st.write(
                    f"• {keyword} — Score: {score:.3f}"
                )

            # STATISTICS
            original_words = len(text.split())

            extractive_words = len(
                extractive_summary.split()
            )

            abstractive_words = len(
                abstractive_summary.split()
            )

            st.divider()

            st.subheader("6. Summary Statistics")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Original Words",
                original_words
            )

            col2.metric(
                "Extractive Words",
                extractive_words
            )

            col3.metric(
                "Abstractive Words",
                abstractive_words
            )

            st.info(
                "The AI-generated summary processes the first "
                "3,000 characters of the document."
            )

        except Exception as error:

            st.error(f"Something went wrong: {error}")
