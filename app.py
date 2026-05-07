import streamlit as st
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from gtts import gTTS
import random
import torch

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="BLIP Image Captioning",
    layout="centered"
)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("AI Image Captioning using BLIP")

st.write(
    "Generate real captions, voice captions, and meme captions using BLIP Transformer"
)

# ---------------------------------------------------
# LOAD BLIP MODEL + PROCESSOR
# ---------------------------------------------------

@st.cache_resource
def load_blip():
    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    return processor, model

processor, model = load_blip()

# ---------------------------------------------------
# GENERATE REAL CAPTION
# ---------------------------------------------------

def generate_caption(image):

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    output = model.generate(**inputs)

    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption

# ---------------------------------------------------
# GENERATE VOICE
# ---------------------------------------------------

def generate_voice(text):

    speech = gTTS(
        text=text,
        lang='en',
        slow=False
    )

    speech.save("voice.mp3")

# ---------------------------------------------------
# GENERATE MEME
# ---------------------------------------------------

def generate_meme(caption):

    meme_templates = [

        f"When {caption}",

        f"POV: {caption}",

        f"Me trying {caption}",

        f"Nobody:\nAbsolutely nobody:\n{caption}",

        f"When AI sees: {caption}",

        f"Expectation vs Reality: {caption}",

        f"That moment when {caption}"
    ]

    return random.choice(meme_templates)

# ---------------------------------------------------
# IMAGE UPLOAD
# ---------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

# ---------------------------------------------------
# SELECT OPTION
# ---------------------------------------------------

option = st.selectbox(

    "Choose Mode",

    [
        "Simple Caption",
        "Voice Caption",
        "Meme Caption"
    ]
)

# ---------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # -----------------------------------------------
    # GENERATE BLIP CAPTION
    # -----------------------------------------------

    with st.spinner("Generating caption..."):

        caption = generate_caption(image)

    # -----------------------------------------------
    # SIMPLE CAPTION
    # -----------------------------------------------

    if option == "Simple Caption":

        st.subheader("Generated Caption")

        st.success(caption)

    # -----------------------------------------------
    # VOICE CAPTION
    # -----------------------------------------------

    elif option == "Voice Caption":

        st.subheader("Generated Caption")

        st.success(caption)

        generate_voice(caption)

        audio_file = open("voice.mp3", "rb")

        audio_bytes = audio_file.read()

        st.audio(audio_bytes, format="audio/mp3")

    # -----------------------------------------------
    # MEME CAPTION
    # -----------------------------------------------

    elif option == "Meme Caption":

        meme_text = generate_meme(caption)

        st.subheader("Generated Meme Caption")

        st.warning(meme_text)