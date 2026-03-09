import streamlit as st
import cv2
import numpy as np
from doctr.io import DocumentFile
from doctr.models import ocr_predictor
from rapidfuzz import process, fuzz
import re
from gtts import gTTS
import base64
import os
import time
from PIL import Image
import tempfile

# ══════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════
st.set_page_config(
    page_title="Medicine Voice Detector",
    page_icon="🔊",
    layout="wide"
)

# Hide all UI elements
st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        .stApp {background: black;}
        .stButton > button {display: none;}
        .stMarkdown, .stText, .stAlert, .stSpinner {display: none;}
        .css-1dp5vir, .css-12oz5g7, p, h1, h2, h3 {color: black !important;}
    </style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════
# TEXT TO SPEECH FUNCTION
# ══════════════════════════════════════════════════
def speak(text):
    """Speak text immediately"""
    try:
        import io
        tts = gTTS(text=text, lang='en', slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        audio_bytes = fp.read()
        
        b64 = base64.b64encode(audio_bytes).decode()
        autoplay_html = f"""
            <audio autoplay>
                <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
            </audio>
        """
        st.markdown(autoplay_html, unsafe_allow_html=True)
        
    except Exception as e:
        print(f"TTS Error: {e}")

# ══════════════════════════════════════════════════
# LOAD DOCTR MODEL
# ══════════════════════════════════════════════════
@st.cache_resource
def load_model():
    """Load docTR model once"""
    try:
        model = ocr_predictor(
            det_arch='db_resnet50',
            reco_arch='crnn_vgg16_bn',
            pretrained=True
        )
        return model
    except Exception as e:
        print(f"Model loading error: {e}")
        return None

# ══════════════════════════════════════════════════
# MEDICINE LIST
# ══════════════════════════════════════════════════
medicine_list = [
    # Common Antibiotics
    "TAXIM", "TAXIM-O", "CEFIXIME", "CERIXIME", "CEFTAZ", "CEFTRIAXONE",
    "AZITHROMYCIN", "AZEE", "AZAX", "ZITHROMAX", "AZIWOK",
    "AMOXICILLIN", "AMOXICLAV", "CLAVAM", "AUGMENTIN", "MOX",
    "DOXYCYCLINE", "DOXY", "DOX",
    "LEVOFLOXACIN", "LEVOFLOX", "LEVOCIN", "LEVOKIND",
    "NORFLOXACIN", "NORFLOX", "NOR",
    "CIPROFLOXACIN", "CIPLOX", "CIFRAN", "CIPROKIND",
    "OFLOXACIN", "OFLOX", "OFLOWOK",
    
    # Painkillers & Fever
    "PARACETAMOL", "CROCIN", "CALPOL", "DOLO", "PCM", "PARA",
    "IBUPROFEN", "BRUFEN", "IBUGESIC", "IBU",
    "DICLOFENAC", "DICLOMAX", "VOVERAN", "DICLOGESIC",
    "MEFENAMIC ACID", "MEFTAL", "PONSTAN",
    "NAPROXEN", "NAPROSYN", "NAXID",
    "KETOROLAC", "KETOROL", "KETOGESIC",
    "ASPIRIN", "ECOSPRIN", "DISPRIN",
    
    # Cold & Allergy
    "CETRIZINE", "CETZINE", "ALERID", "CETIL", "ZYRTEC",
    "LEVOCETRIZINE", "LEVOCET", "XYZAL",
    "LORATADINE", "LORFAST", "LORTEC",
    "FEXOFENADINE", "FEXO", "ALLEGRA",
    "MONTELUKAST", "MONTECOP", "MONTINA", "MONTKIND",
    "AMBROXOL", "ASCORIL", "COSCOPIN", "COREK",
    
    # Diabetes
    "METFORMIN", "GLUMET", "METADOZE", "GLUCOPHAGE",
    "GLIMEPIRIDE", "GLIMY", "GLIPIZIDE",
    "TENELIGLIPTIN", "TENELIA", "TENEPLUS",
    "SITAGLIPTIN", "SITAGLIP", "JANUVIA",
    "PIOGLITAZONE", "PIOZ", "PIOGLOW",
    "VOGLIBOSE", "VOLIX", "VOGLIMAX",
    
    # Blood Pressure
    "AMLODIPINE", "AMLOGARD", "AMLOKIND", "STAMLO",
    "TELMISARTAN", "TELMA", "TELMIKIND", "TELVAS",
    "LOSARTAN", "LOSAKIND", "LOSAR", "LOSACOR",
    "RAMIPRIL", "RAMITACE", "CARDACE",
    "METOPROLOL", "METO", "METOLAR", "BETALOC",
    "NEBIVOLOL", "NEBICARD", "NEBIST",
    "HYDROCHLOROTHIAZIDE", "HCTZ",
    
    # Cholesterol
    "ATORVASTATIN", "ATORVA", "ATORLIP", "LIPICURE",
    "ROSUVASTATIN", "ROSUVAS", "ROZUCOR", "CRESTOR",
    "SIMVASTATIN", "SIMVACOR", "ZOCOR",
    "FENOFIBRATE", "FENOKIND", "LIPIGATE",
    
    # Stomach & Acidity
    "PANTOPRAZOLE", "PANTOCID", "PANTODAC", "PAN",
    "OMEPRAZOLE", "OMIZAC", "OMP", "OMECAP",
    "RABEPRAZOLE", "RABELOC", "RABICIP", "RABEST",
    "ESOMEPRAZOLE", "ESOZ", "ESLOC", "NEXIUM",
    "RANITIDINE", "RANITAC", "ACILOC",
    "FAMOTIDINE", "FAMOCID", "FAMTAC",
    "ONDANSETRON", "ONSET", "EMESET", "ZOFRAN",
    "DICYCLOMINE", "DICYCLO", "CYCLOPAM",
    
    # Vitamins & Supplements
    "BECOZYM", "BECOSULES", "BECOVIT", 
    "SUPRADYN", "SUPRACAL", 
    "ZINCOVIT", "ZINCOREX", "ZINCOD",
    "VITAMIN B12", "MECOBALAMIN", "MECO",
    "VITAMIN D3", "CALCIUM D3", "CALCICHEW",
    "FOLIC ACID", "FOLVITE", "FOLIN",
    "IRON", "FERROUS", "FERSOLATE",
    
    # Ayurvedic & Herbal
    "DABUR", "CHYAWANPRASH", "CHYAWAN", 
    "LIV52", "LIVOGEN", "LIVOMAX",
    "PILEX", "PURIM", "KOFOL",
    "SPEMAN", "TENTEX", "CONFIDO",
    
    # Respiratory & Asthma
    "BUDECORT", "BUDESONIDE", "BUDEFLAM",
    "FORMOTEROL", "FORMONIDE", "FORATEC",
    "DERIPHYLLIN", "THEOPHYLLINE", "PHYLLIN",
    "MONTAIR", "MONTECOP", "MONTEK",
    
    # Skin Care
    "CLOBETASOL", "CLOBETAN", "CLOBEST",
    "MOMETASONE", "MOMATE", "MOMET",
    "HYDROCORTISONE", "CORTISONE",
    "BETAMETHASONE", "BETNOVATE", "BETACAP",
    "TACROLIMUS", "TACROPE", "TACROZ",
    
    # Eye Drops
    "MOXIFLOXACIN", "MOXIFLOX", "VIGAMOX", "MOXI",
    "TOBRAMYCIN", "TOBREX", "TOBACIN",
    "LOTEPREDNOL", "LOTEMAX", "LOTEPRO",
    "ARTELAC", "REFRESH", "TEARS",
    
    # Common Indian Brands
    "CIPLA", "SUN PHARMA", "DR REDDY", "RANBAXY",
    "ALEMBIC", "LUPIN", "CADILA", "TORRENT", "INTAS",
    "MICRO LABS", "MANKIND", "ALKEM", "GLENMARK",
    
    # Additional Common Medicines
    "THYRONORM", "ELTROXIN", "THYROXINE",  # Thyroid
    "MEFLOQUINE", "LARIAM",  # Malaria
    "ALBENDAZOLE", "BENDA", "ZENTEL",  # Worm infections
    "FLUCONAZOLE", "FLUZOL", "FUNGICAP",  # Fungal infections
    "ACYCLOVIR", "ACIVIR", "HERPEX",  # Viral infections
    "TRAMADOL", "TRAMAZAC", "TRAMADAC",  # Severe pain
    "GABAPENTIN", "GABANTIN", "GABAPIN",  # Neuropathic pain
    "PREDNISOLONE", "WYSOLONE",  "glyco" # Steroids
]

medicine_list = [m.upper() for m in medicine_list]

# ══════════════════════════════════════════════════
# IMAGE PROCESSING
# ══════════════════════════════════════════════════
def preprocess_image(img):
    """Simple preprocessing for better OCR"""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return gray

# ══════════════════════════════════════════════════
# MEDICINE MATCHING
# ══════════════════════════════════════════════════
def match_medicines(ocr_text):
    """Find medicines in text"""
    cleaned_text = re.sub(r'[^A-Za-z]', ' ', ocr_text.upper())
    words = [w.strip() for w in cleaned_text.split() if len(w.strip()) > 2]
    
    matched = []
    for word in words:
        result = process.extractOne(word, medicine_list, scorer=fuzz.partial_ratio)
        if result and result[1] >= 70:
            matched.append(result[0])
    
    return list(dict.fromkeys(matched))

# ══════════════════════════════════════════════════
# EXTRACT TEXT WITH DOCTR
# ══════════════════════════════════════════════════
def extract_text(image, model):
    """Extract text using docTR"""
    try:
        pil_img = Image.fromarray(image)
        
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            temp_path = f.name
            pil_img.save(temp_path)
        
        doc = DocumentFile.from_images(temp_path)
        result = model(doc)
        
        os.unlink(temp_path)
        
        text = ""
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        text += word.value + " "
                    text += " "
        
        return text.strip()
        
    except Exception as e:
        print(f"OCR error: {e}")
        return ""

# ══════════════════════════════════════════════════
# MAIN APP - SIMPLE CAMERA INPUT
# ══════════════════════════════════════════════════

# Initialize session state
if 'step' not in st.session_state:
    st.session_state.step = 'start'
    st.session_state.camera_key = 0
    st.session_state.model = None

# Start - Welcome and load model
if st.session_state.step == 'start':
    speak("Welcome to Medicine Voice Detector")
    time.sleep(1)
    speak("Loading model, please wait")
    
    model = load_model()
    if model:
        st.session_state.model = model
        st.session_state.step = 'camera'
        speak("Model loaded. Camera is open. Click when ready.")
        st.rerun()
    else:
        speak("Failed to load model. Please restart")
        st.stop()

# Camera mode - show camera and wait for click
elif st.session_state.step == 'camera':
    # Show camera
    img_file = st.camera_input(
        "Take Photo",
        key=f"cam_{st.session_state.camera_key}",
        label_visibility="collapsed"
    )
    
    if img_file is not None:
        # User clicked - save image
        st.session_state.image_file = img_file
        st.session_state.step = 'process'
        speak("Photo taken. Processing now.")
        st.rerun()

# Process mode - analyze image and speak result
elif st.session_state.step == 'process':
    speak("Reading medicine name")
    
    try:
        # Read image
        bytes_data = st.session_state.image_file.getvalue()
        nparr = np.frombuffer(bytes_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Process
        processed = preprocess_image(img)
        text = extract_text(processed, st.session_state.model)
        medicines = match_medicines(text)
        
        # Speak result
        if medicines:
            if len(medicines) == 1:
                speak(f"Medicine found: {medicines[0]}")
            else:
                speak(f"Medicines found: {', '.join(medicines)}")
        else:
            if text:
                speak("No medicine name found. Please try again.")
            else:
                speak("No text detected. Please ensure good lighting.")
        
        time.sleep(3)
        
        # Back to camera for next scan
        speak("Camera is open. Click to scan another medicine.")
        st.session_state.step = 'camera'
        st.session_state.camera_key += 1
        
    except Exception as e:
        speak("Error processing. Please try again.")
        st.session_state.step = 'camera'
        st.session_state.camera_key += 1
    
    st.rerun()

