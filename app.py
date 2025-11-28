import streamlit as st
import tempfile
import os
from image_analyzer import ImageAnalyzer
from PIL import Image
import numpy as np
import datetime

# Page Config
st.set_page_config(
    page_title="Vision AI Pro",
    page_icon="�️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #FF4B4B;
        color: white;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF;
        border-bottom: 2px solid #FF4B4B;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize Session State for History
if 'history' not in st.session_state:
    st.session_state.history = []

# Initialize Analyzer
# @st.cache_resource
def load_analyzer():
    return ImageAnalyzer()

try:
    with st.sidebar:
        st.title("👁️ Vision AI Pro")
        st.markdown("Powered by **BLIP** & **DETR**")
        with st.spinner("Loading Models..."):
            analyzer = load_analyzer()
        st.success("System Ready")
        st.markdown("---")
        st.markdown("### 📝 Instructions")
        st.markdown("1. Upload an image.")
        st.markdown("2. AI generates a caption.")
        st.markdown("3. AI segments objects.")
        st.markdown("4. Check 'History' for past runs.")

except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# Tabs
tab1, tab2 = st.tabs(["🚀 Analyze", "📜 Recent History"])

with tab1:
    st.header("New Analysis")
    uploaded_file = st.file_uploader("Drop an image here...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Save uploaded file to temp
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") 
        tfile.write(uploaded_file.read())
        tfile.close()
        image_path = tfile.name

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Original")
            st.image(image_path, use_container_width=True)

        # Run Analysis Button
        if st.button("✨ Analyze Image"):
            with st.spinner("Processing..."):
                try:
                    # 1. Caption
                    caption = analyzer.generate_caption(image_path)
                    
                    # 2. Segmentation
                    detected_objects, _ = analyzer.segment_image(image_path)
                    
                    # 3. Visualization
                    vis_image = analyzer.get_visualized_image(image_path, detected_objects)
                    
                    # Add to History
                    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
                    st.session_state.history.insert(0, {
                        "time": timestamp,
                        "caption": caption,
                        "objects": detected_objects,
                        "vis_image": vis_image,
                        "original_path": image_path # Note: Temp files might be deleted, ideally store bytes or copy
                    })
                    
                    # Display Results
                    with col2:
                        st.subheader("Result")
                        if vis_image is not None:
                            st.image(vis_image, use_container_width=True)
                    
                    st.success("Analysis Complete!")
                    
                    st.markdown("### � Caption")
                    st.info(f"**{caption}**")
                    
                    if detected_objects:
                        st.markdown(f"### 📊 Detected Objects ({len(detected_objects)})")
                        
                        # Create a clean table
                        data = [{"Label": obj['label'], "Confidence": f"{obj['score']:.2f}"} for obj in detected_objects]
                        st.table(data)
                    else:
                        st.warning("No objects detected.")

                except Exception as e:
                    st.error(f"An error occurred: {e}")
                finally:
                    # Cleanup temp file
                    try:
                        os.unlink(image_path)
                    except:
                        pass

with tab2:
    st.header("📜 Recent History")
    if not st.session_state.history:
        st.info("No history yet. Analyze an image to see it here!")
    else:
        for i, item in enumerate(st.session_state.history):
            with st.expander(f"⏰ {item['time']} - {item['caption'][:50]}..."):
                h_col1, h_col2 = st.columns(2)
                with h_col1:
                    st.image(item['vis_image'], caption="Segmented Image", use_container_width=True)
                with h_col2:
                    st.markdown(f"**Caption:** {item['caption']}")
                    st.markdown(f"**Objects Found:** {len(item['objects'])}")
                    st.write("Objects:", ", ".join(set([obj['label'] for obj in item['objects']])))
