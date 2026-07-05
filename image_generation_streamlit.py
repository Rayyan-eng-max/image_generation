from google import genai
from google.genai import types
import config
import streamlit as st
from PIL import Image
from io import BytesIO

client = genai.Client(api_key=config.api_key)

def generate_image(prompt, model="gemini-2.5-flash", temperature=0.8):
    try:
        contents = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=prompt)],
            )
        ]

        config_params = types.GenerateContentConfig(
            temperature=temperature,
            candidate_count=1,
            max_output_tokens=2048,
        )

        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config_params,
        )

        if not response.candidates:
            return None, "No candidates returned."

        for part in response.candidates[0].content.parts:
            if getattr(part, "inline_data", None) and part.inline_data.mime_type.startswith("image/"):
                image_bytes = part.inline_data.data
                image = Image.open(BytesIO(image_bytes))
                return image, None

        return None, "No image was generated in the response."

    except Exception as e:
        return None, f"Error during image generation: {str(e)}"

def main():
    st.set_page_config(page_title="AI IMAGE GENERATOR", layout="centered")
    st.title("AI IMAGE GENERATOR")
    st.write("Enter a description to generate a safe and responsible AI image using Gemini.")
    st.info("This app uses Gemini for image generation with streaming responses.")

    prompt = st.text_area(
        "Image Description",
        help="Describe the image you want to generate. Be specific for better results."
    )

    submit = st.button("Generate Image")

    if submit:
        if not prompt.strip():
            st.warning("Please enter an image description.")
        else:
            with st.spinner("Generating image... this may take a few moments."):
                image, error = generate_image(prompt)

            if image:
                st.image(image, caption="Generated Image", use_container_width=True)
                st.session_state.generated_image = image
            else:
                st.error(error or "Failed to generate image. Try again with a different prompt.")

    if "generated_image" in st.session_state:
        buf = BytesIO()
        st.session_state.generated_image.save(buf, format="PNG")
        bytes_im = buf.getvalue()

        st.download_button(
            label="Download Generated Image",
            data=bytes_im,
            file_name="generated_image.png",
            mime="image/png",
        )

if __name__ == "__main__":
    main()