"""
VisionTalk - Image Captioning Web App
Home Page / Landing Page
"""
import streamlit as st
from pathlib import Path
import torch
from model import ImageCaptioningModel

# Page configuration
st.set_page_config(
    page_title="VisionTalk - Image Captioning",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    /* Sidebar - make it VERY visible */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%) !important;
        min-width: 280px !important;
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
        font-size: 1.3rem !important;
        font-weight: 600 !important;
    }
    
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        font-size: 2rem !important;
        font-weight: 800 !important;
    }
    
    /* Sidebar navigation items */
    [data-testid="stSidebarNav"] {
        background-color: rgba(255,255,255,0.1);
        padding: 1.5rem;
        border-radius: 15px;
    }
    
    [data-testid="stSidebarNav"] a {
        font-size: 1.5rem !important;
        padding: 1rem !important;
        margin: 0.5rem 0 !important;
        background: rgba(255,255,255,0.2) !important;
        border-radius: 10px !important;
    }
    
    [data-testid="stSidebarNav"] a:hover {
        background: rgba(255,255,255,0.3) !important;
        transform: translateX(5px);
    }
    
    /* Main content */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 3rem;
    }
    
    /* Make ALL text much larger */
    body, .stMarkdown, p, div, span {
        font-size: 1.4rem !important;
    }
    
    h1 {
        font-size: 4.5rem !important;
    }
    
    h2 {
        font-size: 3.5rem !important;
    }
    
    h3 {
        font-size: 2.5rem !important;
    }
    
    h4 {
        font-size: 2rem !important;
    }
    
    .hero-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 6rem !important;
        font-weight: 900;
        text-align: center;
        margin: 3rem 0;
        line-height: 1.2;
    }
    
    .hero-subtitle {
        text-align: center;
        color: #2c3e50;
        font-size: 2.5rem !important;
        margin-bottom: 4rem;
        font-weight: 700;
    }
    
    .feature-box {
        background: white;
        padding: 3rem;
        border-radius: 20px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.15);
        text-align: center;
        transition: transform 0.3s;
        margin: 1.5rem 0;
        height: 100%;
    }
    
    .feature-box:hover {
        transform: translateY(-10px);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.3);
    }
    
    .feature-icon {
        font-size: 6rem !important;
        margin-bottom: 1.5rem;
    }
    
    .feature-box h3 {
        font-size: 2.2rem !important;
        font-weight: 700;
        margin: 1rem 0;
        color: #2c3e50;
    }
    
    .feature-box p {
        font-size: 1.3rem !important;
        color: #5a6c7d;
        line-height: 1.6;
    }
    
    /* Metrics - make them HUGE */
    [data-testid="stMetricValue"] {
        font-size: 3rem !important;
        font-weight: 900 !important;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 1.6rem !important;
        font-weight: 700 !important;
    }
    
    .cta-button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        padding: 2rem 4rem !important;
        border-radius: 50px !important;
        font-size: 2rem !important;
        font-weight: 900 !important;
        text-align: center;
        text-decoration: none !important;
        display: inline-block;
        margin: 3rem;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
        transition: all 0.3s;
        border: none !important;
        cursor: pointer;
    }
    
    .cta-button:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.6);
    }
    
    /* Buttons */
    .stButton button {
        font-size: 1.6rem !important;
        padding: 1.2rem 2.5rem !important;
        font-weight: 700 !important;
    }
    </style>
""", unsafe_allow_html=True)

# Hero Section
st.markdown("<h1 class='hero-title'>🖼️ VisionTalk</h1>", unsafe_allow_html=True)
st.markdown("<p class='hero-subtitle'>AI-Powered Image Captioning System</p>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Features
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class='feature-box'>
        <div class='feature-icon'>🤖</div>
        <h3>Smart AI</h3>
        <p>Powered by MobileNetV2 CNN and LSTM neural networks to understand and describe images</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class='feature-box'>
        <div class='feature-icon'>⚡</div>
        <h3>Fast & Efficient</h3>
        <p>Optimized for CPU, generates captions in seconds without requiring expensive GPU</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class='feature-box'>
        <div class='feature-icon'>🎯</div>
        <h3>Easy to Use</h3>
        <p>Simple upload and click interface - no technical knowledge required</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# Quick Stats
st.markdown("### 📊 Model Statistics")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("🧠 Parameters", "6.4M")
with col2:
    st.metric("📚 Vocabulary", "~3K words")
with col3:
    st.metric("🖼️ Training Images", "8,091")
with col4:
    st.metric("⏱️ Inference Time", "2-5 sec")

st.markdown("<br><br>", unsafe_allow_html=True)

# How it works
st.markdown("### 🔄 How It Works")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div style='text-align: center; padding: 2rem;'>
        <div style='font-size: 3rem;'>📤</div>
        <h4>1. Upload</h4>
        <p>Upload your image</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style='text-align: center; padding: 2rem;'>
        <div style='font-size: 3rem;'>🔍</div>
        <h4>2. Analyze</h4>
        <p>AI extracts features</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div style='text-align: center; padding: 2rem;'>
        <div style='font-size: 3rem;'>✍️</div>
        <h4>3. Generate</h4>
        <p>Creates description</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div style='text-align: center; padding: 2rem;'>
        <div style='font-size: 3rem;'>✨</div>
        <h4>4. Download</h4>
        <p>Get your caption</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# CTA
st.markdown("""
<div style='text-align: center;'>
    <a href='/📷_Caption_Generator' target='_self'>
        <button class='cta-button'>🚀 Try It Now!</button>
    </a>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            padding: 2rem; border-radius: 15px;'>
    <h3 style='color: white; margin: 0;'>VisionTalk</h3>
    <p style='color: white; margin-top: 1rem;'>
        Built with 🔥 PyTorch • ⚡ Streamlit • 📱 MobileNetV2 • 🧠 LSTM
    </p>
</div>
""", unsafe_allow_html=True)

# Custom CSS for better styling
st.markdown("""
    <style>
    /* Main container */
    .main {
        padding: 2rem;
        background-color: #f8f9fa;
    }
    
    /* Title styling */
    .big-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 4rem !important;
        font-weight: 900;
        text-align: center;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .subtitle {
        text-align: center;
        color: #2c3e50;
        font-size: 1.4rem;
        margin-bottom: 3rem;
        font-weight: 600;
    }
    
    /* Caption box - more vibrant */
    .caption-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2.5rem;
        border-radius: 20px;
        font-size: 1.8rem;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 15px 35px rgba(102, 126, 234, 0.4);
        font-weight: 600;
        animation: fadeIn 0.5s ease-in;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Info boxes with better colors */
    .info-box {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        padding: 2rem;
        border-radius: 15px;
        border-left: 8px solid #2196F3;
        margin: 1.5rem 0;
        color: #1565c0;
        font-size: 1.1rem;
        box-shadow: 0 4px 12px rgba(33, 150, 243, 0.2);
    }
    
    .info-box h4 {
        color: #0d47a1;
        font-size: 1.4rem;
        margin-bottom: 1rem;
    }
    
    .info-box ul {
        color: #1565c0;
        font-size: 1rem;
    }
    
    .success-box {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        padding: 2rem;
        border-radius: 15px;
        border-left: 8px solid #28a745;
        margin: 1.5rem 0;
        color: #155724;
        font-size: 1.1rem;
        box-shadow: 0 4px 12px rgba(40, 167, 69, 0.2);
    }
    
    .warning-box {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        padding: 2rem;
        border-radius: 15px;
        border-left: 8px solid #ffc107;
        margin: 1.5rem 0;
        color: #856404;
        font-size: 1.1rem;
        box-shadow: 0 4px 12px rgba(255, 193, 7, 0.2);
    }
    
    .warning-box h3 {
        color: #856404;
        margin-bottom: 1rem;
    }
    
    /* Section headers */
    .section-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 10px;
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
    }
    
    /* Button styling */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        font-size: 1.3rem;
        padding: 1rem;
        border-radius: 15px;
        border: none;
        font-weight: 700;
        transition: all 0.3s;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    
    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.5);
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    /* File uploader */
    .uploadedFile {
        border: 3px dashed #667eea;
        border-radius: 15px;
        padding: 2rem;
        background-color: #f8f9ff;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* Download button */
    .stDownloadButton>button {
        background-color: #28a745;
        color: white;
        font-weight: 600;
        border-radius: 10px;
        padding: 0.75rem;
    }
    
    .stDownloadButton>button:hover {
        background-color: #218838;
        transform: translateY(-2px);
    }
    
    /* Progress bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model (cached for performance)"""
    checkpoint_path = Path("checkpoints/best_model.pth")
    
    if not checkpoint_path.exists():
        # Try latest model
        checkpoint_path = Path("checkpoints/latest_model.pth")
    
    if not checkpoint_path.exists():
        return None, None, None, "No trained model found"
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        vocab_size = checkpoint['vocab_size']
        word_to_idx = checkpoint['word_to_idx']
        idx_to_word = checkpoint['idx_to_word']
        
        model = ImageCaptioningModel(
            embed_size=256,
            hidden_size=512,
            vocab_size=vocab_size,
            num_layers=1
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        epoch = checkpoint.get('epoch', 'Unknown')
        loss = checkpoint.get('loss', 'Unknown')
        
        return model, word_to_idx, idx_to_word, f"Model trained for {epoch} epochs (Loss: {loss:.4f})"
    
    except Exception as e:
        return None, None, None, f"Error loading model: {str(e)}"

def preprocess_image(image):
    """Preprocess image for the model"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

def generate_caption(image, model, word_to_idx, idx_to_word):
    """Generate caption for an image"""
    image_tensor = preprocess_image(image)
    
    with torch.no_grad():
        caption = model.generate_caption(
            image_tensor, 
            word_to_idx, 
            idx_to_word, 
            max_length=20
        )
    
    return caption

def main():
    # Header
    st.markdown("<h1 class='big-title'>🖼️ VisionTalk</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>✨ AI-Powered Image Captioning System ✨</p>", unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("# 📖 About VisionTalk")
        st.markdown("---")
        st.markdown("""
        ### 🎯 What is this?
        **VisionTalk** uses deep learning to automatically generate 
        natural language descriptions for images.
        
        ### 🏗️ Architecture
        - 🔷 **Encoder**: MobileNetV2 CNN
        - 🔶 **Decoder**: LSTM Network  
        - 📊 **Dataset**: Flickr8k
        
        ### 🚀 How to Use
        1. 📤 Upload an image (JPG, PNG)
        2. ✨ Click "Generate Caption"
        3. 👀 View the AI description!
        
        ---
        """)
        
        st.markdown("### ⚙️ Model Information")
        
    # Load model
    with st.spinner("🔄 Loading model..."):
        model, word_to_idx, idx_to_word, model_info = load_model()
    
    if model is None:
        st.markdown(f"""
        <div class='warning-box'>
            <h3>⚠️ Model Not Found</h3>
            <p>{model_info}</p>
            <p><strong>Please train the model first:</strong></p>
            <code>python train.py</code>
            <p>The model will be saved in <code>checkpoints/</code> folder.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.info("💡 While training, you can check the progress in your terminal. This page will work once training is complete!")
        return
    
    # Show model info in sidebar
    with st.sidebar:
        st.success(f"✅ {model_info}")
        st.markdown(f"**Vocabulary Size**: {len(word_to_idx):,} words")
    
    # Main content area
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("<div class='section-header'>📤 Upload Image</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a JPG or PNG image",
            label_visibility="collapsed"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption='Uploaded Image', use_container_width=True)
            
            # Generate button
            if st.button("✨ Generate Caption", use_container_width=True):
                with st.spinner("🤖 AI is analyzing your image..."):
                    # Simulate processing time for better UX
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)
                    
                    caption = generate_caption(image, model, word_to_idx, idx_to_word)
                    
                    # Store in session state
                    st.session_state['caption'] = caption
                    st.session_state['image'] = image
    
    with col2:
        st.markdown("<div class='section-header'>💬 Generated Caption</div>", unsafe_allow_html=True)
        
        if 'caption' in st.session_state and st.session_state['caption']:
            # Display caption in a beautiful box
            st.markdown(f"""
            <div class='caption-box'>
                "{st.session_state['caption'].capitalize()}"
            </div>
            """, unsafe_allow_html=True)
            
            # Additional info
            st.markdown("""
            <div class='success-box'>
                <strong>✅ Caption Generated Successfully!</strong><br>
                The AI has analyzed the image and generated a natural language description.
            </div>
            """, unsafe_allow_html=True)
            
            # Download option
            col_a, col_b = st.columns(2)
            with col_a:
                st.download_button(
                    label="📥 Download Caption",
                    data=st.session_state['caption'],
                    file_name="caption.txt",
                    mime="text/plain"
                )
            with col_b:
                if st.button("🔄 Try Another Image"):
                    st.session_state.clear()
                    st.rerun()
        else:
            st.markdown("""
            <div class='info-box'>
                <h4>👈 Upload an image to get started!</h4>
                <p>The AI will generate a descriptive caption for your image.</p>
                <br>
                <strong>💡 Tips for best results:</strong>
                <ul>
                    <li>Use clear, well-lit images</li>
                    <li>Focus on scenes with common objects</li>
                    <li>Avoid overly complex or abstract images</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 2rem; border-radius: 15px; margin-top: 3rem; text-align: center;'>
        <h3 style='color: white; margin: 0;'>VisionTalk - Image Captioning with Deep Learning</h3>
        <p style='color: white; margin-top: 1rem; font-size: 1.1rem;'>
            Built with 🔥 PyTorch • ⚡ Streamlit • 📱 MobileNetV2 • 🧠 LSTM
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
