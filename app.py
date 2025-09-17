import streamlit as st
from diffusers import StableDiffusionPipeline
import torch
import re

# Load the pre-trained Stable Diffusion model
@st.cache_resource
def load_model():
    try:
        pipe = StableDiffusionPipeline.from_pretrained(
            "CompVis/stable-diffusion-v1-4",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            safety_checker=None  # Use responsibly
        )
        pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
        pipe.enable_attention_slicing()  # Memory optimization
        if not torch.cuda.is_available():
            st.warning("GPU not available, using CPU. This may be slower.")
        return pipe
    except Exception as e:
        st.error(f"Failed to load model: {str(e)}")
        return None

pipe = load_model()
if pipe is None:
    st.stop()

# Streamlit UI
st.title("Storyboard Generator")
st.markdown("""
Enter a text prompt describing your story. The app will split the prompt into scenes (based on sentences) 
and generate a visual storyboard using Stable Diffusion.
""")

# User input
prompt = st.text_area("Enter your story prompt:", height=150, 
                      placeholder="E.g., A hero walks through a dark forest. He encounters a mysterious creature. They battle fiercely. The hero emerges victorious.")

num_images = st.slider("Number of scenes to generate (max 5 for demo):", min_value=1, max_value=5, value=3)

if st.button("Generate Storyboard"):
    if prompt:
        with st.spinner("Generating storyboard..."):
            # Split prompt into scenes based on sentences
            scenes = re.split(r'[.?!]\s*', prompt.strip())
            scenes = [scene.strip() for scene in scenes if scene.strip()]
            
            # Limit to user-selected number
            scenes = scenes[:num_images]
            
            # Generate images
            storyboard = []
            for i, scene in enumerate(scenes):
                try:
                    image = pipe(scene, num_inference_steps=20 if not torch.cuda.is_available() else 30, guidance_scale=7.5).images[0]
                    storyboard.append(image)
                except Exception as e:
                    st.error(f"Error generating image for scene {i+1}: {str(e)}")
                    continue
            
            # Display storyboard
            if storyboard:
                st.subheader("Generated Storyboard")
                cols = st.columns(min(len(storyboard), 3))
                for idx, (col, img, desc) in enumerate(zip(cols * ((len(storyboard) // 3) + 1), storyboard, scenes)):
                    with cols[idx % len(cols)]:
                        st.image(img, caption=f"Scene {idx+1}: {desc}", use_column_width=True)
            else:
                st.warning("No images generated. Please try a different prompt.")
    else:
        st.warning("Please enter a prompt.")

# Deployment Instructions
st.markdown("""
### Deployment Instructions:
1. Run in GitHub Codespaces with `streamlit run app.py` (use forwarded port or `npx localtunnel --port 8501`).
2. Ensure GPU support with a compatible machine type and CUDA 12.1.
3. Commit to GitHub for reproducibility.
""")