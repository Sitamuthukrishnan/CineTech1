import streamlit as st
import nltk
from nltk.tokenize import sent_tokenize
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import io

# Download NLTK data (runs once)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('punkt')
    nltk.download('vader_lexicon')

# Initialize AI models
@st.cache_resource
def load_models():
    sentiment_analyzer = SentimentIntensityAnalyzer()
    dialogue_generator = pipeline("text-generation", model="gpt2", max_length=100)  # Increased max_length for better rewriting
    return sentiment_analyzer, dialogue_generator

sentiment_analyzer, dialogue_generator = load_models()

# Set page config
st.set_page_config(page_title="CineHack.ai", page_icon="🎬", layout="wide")

# App title and description
st.title("🎬 CineHack.ai - AI Script Analyzer & Developer")
st.markdown("Upload a movie script (.txt) to analyze emotions, pacing, and generate new dialogue. Export a polished PDF!")

# File uploader
uploaded_file = st.file_uploader("Choose a script file (.txt)", type=["txt"])

if uploaded_file is not None:
    # Read the script
    script_text = uploaded_file.read().decode("utf-8")
    st.success("Script uploaded successfully!")

    # Split script into lines
    lines = script_text.split("\n")
    dialogue_lines = [line.strip() for line in lines if ":" in line and not line.strip().startswith("INT.") and not line.strip().startswith("EXT.")]

    # Sentiment Analysis
    st.subheader("Sentiment Analysis")
    sentiments = []
    for line in dialogue_lines:
        scores = sentiment_analyzer.polarity_scores(line)
        character = line.split(":")[0].strip()
        sentiments.append({"Character": character, "Line": line, "Positive": scores["pos"], "Negative": scores["neg"], "Neutral": scores["neu"]})
    
    sentiment_df = pd.DataFrame(sentiments)
    if not sentiment_df.empty:
        st.write("Emotion breakdown per dialogue line:")
        st.dataframe(sentiment_df[["Character", "Line", "Positive", "Negative", "Neutral"]])
        
        # Plot sentiment
        fig, ax = plt.subplots()
        sentiment_df.groupby("Character")[["Positive", "Negative", "Neutral"]].mean().plot(kind="bar", ax=ax)
        ax.set_title("Average Sentiment per Character")
        ax.set_ylabel("Score")
        st.pyplot(fig)
    else:
        st.warning("No dialogue found in the script.")

    # Pacing Analysis
    st.subheader("Pacing Analysis")
    scene_changes = [line for line in lines if line.strip().startswith("INT.") or line.strip().startswith("EXT.")]
    scene_counts = len(scene_changes)
    dialogue_count = len(dialogue_lines)
    pacing_score = dialogue_count / (scene_counts + 1)  # Avoid division by zero
    st.write(f"Script has {scene_counts} scenes and {dialogue_count} dialogue lines.")
    st.write(f"Pacing Score: {pacing_score:.2f} dialogue lines per scene (higher means faster-paced).")

    # Plot pacing
    fig, ax = plt.subplots()
    scenes = range(1, scene_counts + 1)
    ax.plot(scenes, [dialogue_count / (scene_counts + 1)] * scene_counts, label="Avg Dialogue/Scene", linestyle="--")
    ax.set_title("Pacing: Dialogue Distribution")
    ax.set_xlabel("Scene")
    ax.set_ylabel("Dialogue Lines")
    ax.legend()
    st.pyplot(fig)

    # Generate New Dialogue
    st.subheader("Generate New Dialogue")
    if st.button("Generate New Dialogue"):
        last_line = dialogue_lines[-1] if dialogue_lines else "Let's start a new scene!"
        prompt = f"Continue this dialogue: {last_line}"
        new_dialogue = dialogue_generator(prompt, num_return_sequences=1, max_length=50)[0]["generated_text"]
        st.write("Suggested Dialogue:")
        st.write(new_dialogue)

    # Export Polished Script as PDF
    st.subheader("Export Polished Script")
    if st.button("Export Polished Script as PDF"):
        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(pdf_buffer, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []
        
        # Add title
        story.append(Paragraph("Polished Script by CineHack.ai", styles["Title"]))
        story.append(Spacer(1, 12))
        
        # Add script with developed dialogues
        for line in lines:
            if ":" in line and not line.strip().startswith("INT.") and not line.strip().startswith("EXT."):
                # Develop the sentence using AI
                prompt = f"Improve and develop this movie dialogue to make it more engaging and polished: {line}"
                developed_line = dialogue_generator(prompt, num_return_sequences=1, max_length=150)[0]["generated_text"].strip()
                story.append(Paragraph(developed_line, styles["Normal"]))
            else:
                story.append(Paragraph(line, styles["Normal"]))
            story.append(Spacer(1, 12))
        
        doc.build(story)
        st.download_button(
            label="Download PDF",
            data=pdf_buffer.getvalue(),
            file_name="polished_script.pdf",
            mime="application/pdf"
        )

else:
    st.info("Please upload a script to start analyzing!")

