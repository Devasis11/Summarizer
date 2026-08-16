import os
import validators
import streamlit as st

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import (
    YoutubeLoader,
    UnstructuredURLLoader
)


load_dotenv()


st.set_page_config(
    page_title="AI Content Summarizer",
    page_icon="🦜",
    layout="centered"
)


st.title("🦜 AI Content Summarizer")
st.subheader("Summarize YouTube Videos or Websites")


groq_api_key = os.getenv("GROQ_API_KEY")


if not groq_api_key:
    st.error(
        "GROQ_API_KEY is not configured. "
        "Please add it to your .env file."
    )
    st.stop()


generic_url = st.text_input(
    "Enter a YouTube video or website URL",
    placeholder=(
        "https://www.youtube.com/watch?v=... "
        "or https://example.com"
    )
)


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=groq_api_key,
    temperature=0
)


prompt_template = """
Provide a clear and concise summary of the following content
in approximately 300 words.

Focus on:

- Main ideas
- Important facts
- Key conclusions

Content:
{text}
"""


prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["text"]
)


if st.button("Summarize Content", type="primary"):

    if not generic_url.strip():
        st.warning("Please enter a URL.")

    elif not validators.url(generic_url):
        st.error("Please enter a valid URL.")

    else:
        try:
            with st.spinner("Loading and summarizing content..."):

                # YouTube URL
                if (
                    "youtube.com" in generic_url
                    or "youtu.be" in generic_url
                ):
                    loader = YoutubeLoader.from_youtube_url(
                        generic_url,
                        add_video_info=False
                    )

                # Website URL
                else:
                    loader = UnstructuredURLLoader(
                        urls=[generic_url],
                        ssl_verify=False,
                        headers={
                            "User-Agent": (
                                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                "AppleWebKit/537.36 "
                                "(KHTML, like Gecko) "
                                "Chrome/116.0.0.0 Safari/537.36"
                            )
                        }
                    )

                # Load documents
                docs = loader.load()

                if not docs:
                    st.error(
                        "Could not extract any content "
                        "from the provided URL."
                    )
                    st.stop()

                # Create summarization chain
                chain = load_summarize_chain(
                    llm,
                    chain_type="stuff",
                    prompt=prompt
                )

                # Generate summary
                output_summary = chain.invoke(
                    {"input_documents": docs}
                )

                summary = output_summary["output_text"]

                st.success("Summary generated successfully!")

                st.subheader("Summary")
                st.write(summary)

        except Exception as e:
            st.error("An error occurred while processing the URL.")
            st.exception(e)