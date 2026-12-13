import streamlit as st
import pymupdf
import easyocr
import cv2
import numpy as np
import re
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import time
import pandas as pd
import json

# PDF Extraction Function
def extract_pdf_text(uploaded_file):
    pdf = pymupdf.open(
        stream=uploaded_file.getvalue(),
        filetype="pdf"
    )

    extracted_text = ""

    for page in pdf:
        extracted_text += page.get_text()

    pdf.close()

    return extracted_text

# Image OCR Function
@st.cache_resource
def load_ocr_reader():
    return easyocr.Reader(
        ['en'],
        gpu=False,
        download_enabled=True,
        verbose=False
    )
def preprocess_image(image_bytes):
    image_array = np.frombuffer(image_bytes, np.uint8)

    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Increase image resolution
    resized = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    # Improve contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(resized)

        # Remove noise
    denoised = cv2.fastNlMeansDenoising(
        enhanced,
        None,
        10,
        7,
        21
    )

    # Improve text clarity
    threshold = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    return threshold
    
def extract_image_text(uploaded_file):
    print("### extract_image_text FUNCTION CALLED ###")

    reader = load_ocr_reader()
    print("### OCR READER LOADED SUCCESSFULLY ###")
    
    image_bytes = uploaded_file.getvalue()

    processed_image = preprocess_image(image_bytes)

    results = reader.readtext(
        processed_image,
        detail=1,
        paragraph=False
    )
    
    # OCR Diagnostic Output
    print("\n========== OCR DIAGNOSTICS ==========")

    for bbox, text, confidence in results:

        x_center = sum(point[0] for point in bbox) / 4
        y_center = sum(point[1] for point in bbox) / 4

        print(
            f"Text: {text} | "
            f"X: {x_center:.1f} | "
            f"Y: {y_center:.1f} | "
            f"Confidence: {confidence:.2f}"
        )

    print("========== END DIAGNOSTICS ==========\n")
        
    # Group OCR results by their vertical position
    rows = []

    for bbox, text, confidence in results:

        y_center = sum(point[1] for point in bbox) / 4
        x_center = sum(point[0] for point in bbox) / 4

        matched = False

        for row in rows:

            if abs(row["y"] - y_center) < 8:

                row["items"].append((x_center, text))
                matched = True
                break

        if not matched:

            rows.append({
                "y": y_center,
                "items": [(x_center, text)]
            })

    # Sort rows from top to bottom
    rows.sort(key=lambda row: row["y"])

    extracted_text = []

    for row in rows:

        row["items"].sort(key=lambda item: item[0])

        line = " ".join(
            item[1] for item in row["items"]
        )

        extracted_text.append(line)

    return "\n".join(extracted_text)

def detect_report_type(report_text):
    text = report_text.lower()

    report_categories = {

        "CBC / Blood Test": [
            "cbc", "hemoglobin", "haemoglobin",
            "wbc", "rbc", "platelet", "hematocrit"
        ],

        "Liver Function Test": [
            "lft", "sgot", "sgpt", "bilirubin",
            "alt", "ast", "alkaline phosphatase"
        ],

        "Kidney Function Test": [
            "kft", "creatinine", "blood urea",
            "bun", "egfr"
        ],

        "Thyroid Profile": [
            "tsh", "thyroid", "t3", "t4"
        ],

        "Lipid Profile": [
            "cholesterol", "hdl", "ldl",
            "triglycerides"
        ],

        "Vitamin Profile": [
            "vitamin b12", "vitamin d",
            "25-oh vitamin d"
        ],

        "Urine Test": [
            "urine routine", "urine analysis",
            "urine microscopy"
        ],

        "MRI Report": [
            "mri", "magnetic resonance imaging"
        ],

        "CT Scan": [
            "ct scan", "computed tomography"
        ],

        "X-Ray Report": [
            "x-ray", "xray", "radiograph"
        ],

        "Ultrasound Report": [
            "ultrasound", "sonography"
        ],

        "ECG Report": [
            "ecg", "electrocardiogram"
        ]
    }

    scores = {}

    for category, keywords in report_categories.items():
        scores[category] = sum(
            1 for keyword in keywords if keyword in text
        )

    best_category = max(scores, key=scores.get)

    if scores[best_category] == 0:
        return "Other / Requires Review"

    return best_category

# ---------------- HEALTH PARAMETER VISUALIZATION ----------------

def clean_report_text(text):

    lines = text.split("\n")
    cleaned_lines = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        # Remove common administrative identifiers
        if re.search(
            r'^(patient id|registration id|lab id|sample id|barcode)\s*[:#-]',
            line,
            re.IGNORECASE
        ):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


st.set_page_config(
    page_title="SehatScan AI",
    page_icon="🧬",
    layout="wide"
)

# ---------------- PAGE NAVIGATION ----------------

if "current_page" not in st.session_state:
    st.session_state.current_page = "home"

# ---------------- GEMINI AI CONFIGURATION ----------------

load_dotenv()

@st.cache_resource
def get_gemini_client():

    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None

    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return None

    return genai.Client(api_key=api_key)


gemini_client = get_gemini_client()

# ---------------- GENERIC MEDICAL PARAMETER EXTRACTION ----------------

def extract_medical_parameters(report_text, image_bytes=None, mime_type=None):

    if gemini_client is None:
        return []

    prompt = f"""
    Analyze the following medical report and extract all
    clearly identifiable medical parameters and findings.

    Return ONLY a valid JSON array.

    For each parameter, include:

    - parameter: Name of the medical parameter
    - actual_value: Value mentioned in the report
    - unit: Unit of measurement, if available
    - reference_range: Reference range printed in the report
    - status: Normal, Low, High, or Not Available

    Important instructions:

    1. Extract parameters from ANY type of medical report.
    2. Do not restrict extraction to CBC or blood reports.
    3. Do not invent missing values or reference ranges.
    4. Never mistake a reference range for an actual value.
    5. Use Not Available if information is unclear or missing.
    6. Determine status only when the actual value and
       reference range are clearly available.
    7. For imaging reports like MRI, do not create
       artificial numerical parameters.
    8. Preserve the original values and units accurately.
    9. Return an empty array [] if no parameters are found.

    REPORT:
    {report_text}
    """

    try:

        if image_bytes:
            image_part = types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type
            )

            response = gemini_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[prompt, image_part]
            )

        else:
            response = gemini_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )

        response_text = response.text or "[]"

        response_text = response_text.strip()

        response_text = response_text.replace("```json", "")
        response_text = response_text.replace("```", "")

        try:
            parameters = json.loads(response_text)
            return parameters

        except json.JSONDecodeError:
            print("INVALID JSON RESPONSE:", response_text)
            return []

    except Exception as e:

        print("PARAMETER EXTRACTION ERROR:", repr(e))

        return "[]"
    
# ---------------- AI MEDICAL SCANNING ANIMATION ----------------

def show_scanning_animation():

    import streamlit.components.v1 as components

    components.html("""
    <div style="
        height: 420px;
        background: linear-gradient(135deg, #071a2e, #102f50);
        border-radius: 20px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        color: white;
        font-family: Arial;
        overflow: hidden;
        position: relative;
    ">

        <div style="position: relative; width: 180px; height: 280px;">

            <div style="
                font-size: 150px;
                text-align: center;
                line-height: 280px;
                filter: drop-shadow(0 0 15px #38bdf8);
            ">🧍</div>

            <div style="
                position: absolute;
                left: 0;
                width: 100%;
                height: 4px;
                background: #38bdf8;
                box-shadow: 0 0 20px #38bdf8;
                animation: scan 2.5s linear infinite;
            "></div>

        </div>

        <h3 style="color: #7dd3fc;">
            AI Medical Scanning in Progress
        </h3>

        <p id="status" style="font-size: 15px;">
            Reading your medical report...
        </p>

        <style>
            @keyframes scan {
                0% { top: 0; }
                100% { top: 100%; }
            }
        </style>

        <script>
            const messages = [
                "Reading your medical report...",
                "Extracting medical parameters...",
                "Identifying important findings...",
                "AI is analyzing your report...",
                "Preparing your health insights..."
            ];

            let index = 0;

            setInterval(() => {
                index = (index + 1) % messages.length;
                document.getElementById("status").innerText =
                    messages[index];
            }, 2500);
        </script>

    </div>
    """, height=440)

# ---------------- MEDICAL REPORT AI ANALYSIS ----------------

def analyze_medical_report(report_text):

    if gemini_client is None:
        return "Gemini API key not found. Check your .env file."

    prompt = f"""
    Analyze this medical report and explain it in simple English.

    Include these sections:

    1. Overall Summary
    2. Important Findings
    3. Explanation of Abnormal Findings
    4. Possible Medical Significance
    5. Points to Discuss with a Doctor

    Instructions:
    - Focus only on information present in the report.
    - Explain medical terms in simple language.
    - Do not invent values or findings.
    - Do not give a definitive diagnosis.
    - Do not prescribe medicines.
    - Keep the explanation clear and concise.

    REPORT:
    {report_text}
    """

    for attempt in range(3):

        try:
            response = gemini_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )
            print("GEMINI RESPONSE:", response.text)
            return response.text or "No analysis was generated."

        except Exception as e:

            print("GEMINI API ERROR:", repr(e))

            error_message = str(e).lower()

            temporary_errors = [
                "503", "429", "500", "502", "504",
                "unavailable", "resource_exhausted",
                "timeout", "rate limit"
            ]

            if any(error in error_message for error in temporary_errors):

                if attempt < 2:
                    wait_time = 2 * (attempt + 1)
                    print(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)

                else:
                    return None

            else:
                return None

    return None

    # ---------------- HINDI TRANSLATION ----------------

def translate_to_hindi(analysis):

    if gemini_client is None:
        return "Gemini API key not found."

    prompt = f"""
    Translate the following medical report analysis into
    simple and easy-to-understand Hindi.

    Instructions:
    - Preserve all medical findings and values accurately.
    - Do not add new medical information.
    - Keep medical terms in English wherever helpful.
    - Do not change the meaning.
    - Use clear Hindi.

    ANALYSIS:
    {analysis}
    """

    try:
        print("GEMINI REQUEST STARTED")
        start_time = time.time()
        
        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )
        
        print("GEMINI ANALYSIS TIME:", round(time.time() - start_time, 2), "seconds")
        
        if response.text:
            return response.text
        
    except Exception as e:
        print("HINDI TRANSLATION ERROR:", repr(e))
        return "Hindi translation is temporarily unavailable."

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080b1c, #101630, #160e2b);
    color: #ffffff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #ffffff !important;
}

p {
    color: #c4cbe3;
}

.hero {
    background: linear-gradient(120deg, #151c3d, #252052);
    border: 1px solid #39356f;
    border-radius: 25px;
    padding: 65px 45px;
    margin-top: 20px;
    box-shadow: 0 0 35px rgba(112, 72, 255, 0.15);
}

.hero-tag {
    color: #67d5ff;
    font-size: 14px;
    letter-spacing: 3px;
    font-weight: bold;
}

.hero-title {
    font-size: 48px;
    font-weight: 800;
    line-height: 1.2;
    margin-top: 20px;
}

.gradient-text {
    background: linear-gradient(90deg, #00c6ff, #a66cff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-description {
    font-size: 17px;
    line-height: 1.8;
    margin-top: 20px;
}

.section-title {
    font-size: 32px;
    font-weight: 750;
    text-align: center;
    margin-top: 65px;
    margin-bottom: 10px;
}

.section-subtitle {
    text-align: center;
    color: #aeb8d5;
    margin-bottom: 35px;
}

.feature-card {
    background: linear-gradient(145deg, #171e3d, #11162d);
    border: 1px solid #343966;
    border-radius: 18px;
    padding: 25px;
    min-height: 190px;
    margin-bottom: 20px;
    transition: all 0.3s ease;
}

.feature-card:hover {
    transform: translateY(-7px);
    border-color: #8a65ff;
    box-shadow: 0 0 22px rgba(112, 72, 255, 0.25);
}

.feature-icon {
    font-size: 34px;
}

.feature-card h3 {
    font-size: 19px;
    margin-top: 15px;
}

.feature-card p {
    font-size: 14px;
    line-height: 1.6;
}

.step-card {
    background: #151b36;
    border: 1px solid #343966;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
    min-height: 180px;
}

.step-number {
    font-size: 28px;
    color: #8e75ff;
    font-weight: bold;
}

.report-box {
    background: linear-gradient(135deg, #171f40, #211b46);
    border: 1px solid #51448d;
    border-radius: 20px;
    padding: 30px;
}

.stButton > button {
    background: linear-gradient(90deg, #7048ff, #00a6ff);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover {
    box-shadow: 0 0 20px #7048ff;
    border: none;
    color: white;
}

.footer {
    text-align: center;
    color: #8994b5;
    padding: 35px;
    margin-top: 60px;
    border-top: 1px solid #292e50;
}

</style>
""", unsafe_allow_html=True)

# ---------------- BRAND HEADER ----------------

st.markdown("## 🧬 SehatScan AI")

# ---------------- HERO SECTION ----------------

# ---------------- PAGE 1: HOME DASHBOARD ----------------

if st.session_state.current_page == "home":

    st.html("""
    <div class="hero" id="home">

        <div class="hero-tag">✦ INTELLIGENT HEALTHCARE TECHNOLOGY</div>

        <div class="hero-title">
            Your Health Reports,<br>
            <span class="gradient-text">Decoded by AI.</span>
        </div>

        <div class="hero-description">
            Understand your medical reports without the confusion.
            Upload your reports, explore health parameters and receive
            easy-to-understand AI-powered explanations in Hindi and English.
        </div>

    </div>
    """)

    st.write("")

    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button("🚀 Get Started", use_container_width=True):
            st.session_state.current_page = "upload"
            st.rerun()

    with col2:
        st.markdown(
            '<a href="#features" style="text-decoration:none;">'
            '<div style="background:#20264a;padding:12px;text-align:center;'
            'border-radius:10px;color:white;border:1px solid #55518d;">'
            'Explore Features ↓</div></a>',
            unsafe_allow_html=True
        )

    # ---------------- FEATURES SECTION ----------------

    st.markdown('<div id="features"></div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="section-title">
        Everything You Need to Understand Your Health
    </div>

    <div class="section-subtitle">
        Smart tools designed to make medical reports easier to understand.
    </div>
    """, unsafe_allow_html=True)

    features = [
        ("🩸", "Blood Report Analysis",
         "Understand important blood parameters such as Hb, RBC, WBC and platelets."),
        ("🦋", "Thyroid Report Analysis",
         "Explore thyroid parameters such as TSH, T3 and T4."),
        ("❤️", "Lipid Profile Analysis",
         "Understand cholesterol, HDL, LDL and triglyceride values."),
        ("🧬", "AI Report Interpretation",
         "Get simple explanations of medical terms and report findings."),
        ("📊", "Health Visualization",
         "View medical parameters through charts, graphs and visual summaries."),
        ("📈", "Report Comparison",
         "Compare previous and recent reports to understand changing values."),
        ("🌐", "Multilingual Assistant",
         "Understand medical information through Hindi and English explanations."),
        ("📥", "Downloadable Summary",
         "Generate an easy-to-read PDF summary of your analyzed report.")
    ]

    for i in range(0, len(features), 4):

        cols = st.columns(4)

        for j, col in enumerate(cols):

            if i + j < len(features):

                icon, title, description = features[i + j]

                with col:
                    st.markdown(f"""
                    <div class="feature-card">
                        <div class="feature-icon">{icon}</div>
                        <h3>{title}</h3>
                        <p>{description}</p>
                    </div>
                    """, unsafe_allow_html=True)

    # ---------------- HOW IT WORKS ----------------

    st.markdown("""
    <div class="section-title">
        How SehatScan AI Works
    </div>

    <div class="section-subtitle">
        Three simple steps towards understanding your medical reports.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    steps = [
        ("01", "📤 Upload Your Report",
        "Upload your medical report in PDF or image format."),
        ("02", "🧠 AI Analysis",
        "Our system extracts and evaluates the available parameters."),
        ("03", "📊 Understand Results",
        "Explore values, explanations and visual health insights.")
    ]

    for col, step in zip([c1, c2, c3], steps):

        with col:
            st.markdown(f"""
            <div class="step-card">
                <div class="step-number">{step[0]}</div>
                <h3>{step[1]}</h3>
                <p>{step[2]}</p>
            </div>
            """, unsafe_allow_html=True)

    # ---------------- SAMPLE REPORT SECTION ----------------

    st.markdown("""
    <div class="section-title">
        From Medical Data to Meaningful Insights
    </div>

    <div class="section-subtitle">
        See how complex medical values can become easier to understand.
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="report-box">
        <h3>📄 Sample Blood Report</h3>
        <p>Hemoglobin (Hb) &nbsp;&nbsp; 10.2 g/dL</p>
        <p>WBC &nbsp;&nbsp; 7,500 cells/µL</p>
        <p>Platelets &nbsp;&nbsp; 2,50,000 /µL</p>
        <p>RBC &nbsp;&nbsp; 4.5 million/µL</p>
        <br>
        <small>Illustrative sample data only</small>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="report-box">
        <h3>✨ AI-Generated Insights</h3>
        <p>🟠 Hemoglobin: Below the illustrative reference range.</p>
        <p>🟢 WBC: Within the illustrative reference range.</p>
        <p>🟢 Platelets: Within the illustrative reference range.</p>
        <p>🟢 RBC: Within the illustrative reference range.</p>
        <br>
        <small>Actual interpretation depends on laboratory ranges and patient context.</small>
        </div>
        """, unsafe_allow_html=True)

# ---------------- PAGE 2: UPLOAD & ANALYSIS ----------------

elif st.session_state.current_page == "upload":

    if st.button("← Back to Home"):
        st.session_state.current_page = "home"
        st.rerun()

    st.markdown("""
    <div class="section-title">
        Ready to Understand Your Report?
    </div>

    <div class="section-subtitle">
        Upload your medical report to get a clear explanation.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📤 Upload Your Medical Report")

    uploaded_file = st.file_uploader(
        "Choose your report",
        type=["pdf", "png", "jpg", "jpeg"]
    )

    # Show analysis only after a file is uploaded

    if uploaded_file:

        file_key = uploaded_file.name + str(uploaded_file.size)

        if st.session_state.get("current_upload_key") != file_key:
            
            print("CURRENT KEY:", st.session_state.get("current_upload_key"))
            print("NEW FILE KEY:", file_key)
            print("SHOW REPORT:", st.session_state.get("show_report"))

            st.session_state["current_upload_key"] = file_key
            st.session_state["report_ready"] = False
            st.session_state["show_report"] = False
            st.session_state.pop("extracted_text", None)
            st.session_state.pop("health_parameters", None)
            
            st.session_state.pop("medical_analysis", None)
            st.session_state.pop("analysis_file_key", None)
            st.session_state.pop("hindi_analysis", None)
            st.session_state.pop("hindi_analysis_file_key", None)
        
        print("AFTER UPLOAD CHECK:", st.session_state.get("current_upload_key"))
        print("REPORT READY:", st.session_state.get("report_ready"))
        print("SHOW REPORT:", st.session_state.get("show_report"))
        scan_placeholder = st.empty()

        if not st.session_state.get("report_ready", False):
            with scan_placeholder.container():
                show_scanning_animation()

        if (
            "extracted_text" not in st.session_state
            or "health_parameters" not in st.session_state
        ):

            if uploaded_file.name.lower().endswith(".pdf"):
                extracted_text = extract_pdf_text(uploaded_file)

            elif uploaded_file.name.lower().endswith((".jpg", ".jpeg", ".png")):
                extracted_text = extract_image_text(uploaded_file)

            else:
                extracted_text = ""

            extracted_text = clean_report_text(extracted_text)

            print("DEBUG OCR TEXT:", repr(extracted_text[:500]))
            print("DEBUG TEXT LENGTH:", len(extracted_text))

            if uploaded_file.name.lower().endswith((".jpg", ".jpeg", ".png")):

                image_bytes = uploaded_file.getvalue()

                if uploaded_file.name.lower().endswith(".png"):
                    mime_type = "image/png"
                else:
                    mime_type = "image/jpeg"

                health_parameters = extract_medical_parameters(
                    extracted_text, image_bytes, mime_type
                )

            else:
                health_parameters = extract_medical_parameters(extracted_text)

            st.session_state["extracted_text"] = extracted_text
            st.session_state["health_parameters"] = health_parameters

        else:
            extracted_text = st.session_state["extracted_text"]
            health_parameters = st.session_state["health_parameters"]

        print("EXTRACTED MEDICAL PARAMETERS:", health_parameters)
        
        if (
            isinstance(health_parameters, list)
            and len(health_parameters) > 0
            and st.session_state.get("show_report", False)
        ):
            st.subheader("📊 Health Parameters Analysis")

            results_data = []

            for item in health_parameters:

                parameter = item.get("parameter", "Unknown")
                actual_value = item.get("actual_value", "Not Available")
                unit = item.get("unit", "")
                reference_range = item.get("reference_range", "Not Available")
                status = item.get("status", "Not Available")

                if actual_value == "Not Available":
                    actual_value_display = actual_value

                elif unit and unit != "Not Available":
                    actual_value_display = f"{actual_value} {unit}"

                else:
                    actual_value_display = actual_value
                    
                if isinstance(reference_range, dict):
                    reference_range = (
                        f"{reference_range.get('low', 'Not Available')} - "
                        f"{reference_range.get('high', 'Not Available')}"
                    )

                results_data.append({
                    "Parameter": parameter,
                    "Actual Value": actual_value_display,
                    "Reference Range": reference_range,
                    "Status": status
                })

            results_df = pd.DataFrame(
                results_data,
                columns=[
                    "Parameter",
                    "Actual Value",
                    "Reference Range",
                    "Status"
                ]
            )
            
                    # Health Overview
            st.subheader("🩺 Health Overview")

            normal_count = sum(
                1 for item in health_parameters
                if item.get("status") == "Normal"
            )

            low_count = sum(
                1 for item in health_parameters
                if item.get("status") == "Low"
            )

            high_count = sum(
                1 for item in health_parameters
                if item.get("status") == "High"
            )

            unavailable_count = sum(
                1 for item in health_parameters
                if item.get("status") == "Not Available"
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("🟢 Normal", normal_count)
            col2.metric("🔴 Low", low_count)
            col3.metric("🟠 High", high_count)
            col4.metric("⚪ Not Available", unavailable_count)
            
                    # Abnormal Findings
            st.subheader("⚠️ Abnormal Findings")

            abnormal_found = False

            for item in health_parameters:

                name = item.get("parameter", "Unknown")
                status = item.get("status", "Not Available")
                value = item.get("actual_value", "Not Available")
                unit = item.get("unit", "")
                reference = item.get("reference_range", "Not Available")

                if status in ["Low", "High"]:

                    abnormal_found = True

                    if isinstance(reference, dict):
                        reference = (
                            f"{reference.get('low', 'Not Available')} - "
                            f"{reference.get('high', 'Not Available')}"
                        )

                    st.markdown(
                        f"""
                        <div style="
                        background: #fff1f2;
                        border-left: 5px solid #e11d48;
                        padding: 18px;
                        border-radius: 12px;
                        margin-bottom: 12px;
                        color: #1f2937;
                        ">
                        <h4 style="color: #be123c; margin: 0 0 12px 0;">
                        ⚠️ {name} — {status}
                        </h4>
                        <p style="color: #374151; font-size: 16px; font-weight: 500; margin-top: 18px;">
                            <b style="color: #1f2937;">Actual Value:</b> {value} {unit}
                        </p>

                        <p style="color: #374151; font-size: 16px; font-weight: 500; margin-top: 14px;">
                            <b style="color: #1f2937;">Reference Range:</b> {reference}
                        </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            if not abnormal_found:
                st.info("No clearly identified abnormal parameters.")
            
            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            print("EXTRACTED HEALTH PARAMETERS:", health_parameters)
            
            print("OCR TEXT:", extracted_text[:1500])

        if extracted_text.strip():
            
            file_key = uploaded_file.name + str(uploaded_file.size)

            if st.session_state.get("analysis_file_key") != file_key:
                
                # Clear previous report analysis
                st.session_state.pop("medical_analysis", None)
                st.session_state.pop("hindi_analysis", None)
                st.session_state.pop("hindi_analysis_file_key", None)

                with st.spinner("AI is carefully analyzing your report..."):
                    
                    print("DEBUG: Calling Gemini Analysis Function")
                    analysis = analyze_medical_report(extracted_text)
                    print("DEBUG: Analysis Result:", analysis)
                    
                if analysis:
                    
                    st.session_state["medical_analysis"] = analysis
                    st.session_state["analysis_file_key"] = file_key
                    st.session_state["report_ready"] = True
                        
                else:
                    st.error(
                        "AI analysis is temporarily unavailable. "
                        "Please try again."
                    )
                    
                    if st.button("🔄 Retry Analysis"):
                        st.rerun()
                
        if (
            st.session_state.get("report_ready", False)
            and not st.session_state.get("show_report", False)
        ):
            st.markdown("---")

            st.markdown("""
            <div style="
                text-align: center;
                padding: 20px 0 10px 0;
            ">
                <h1 style="
                    font-size: 34px;
                    font-weight: 800;
                    background: linear-gradient(90deg, #a78bfa, #38bdf8);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                    margin-bottom: 10px;
                    letter-spacing: 0.5px;
                ">
                    ✨ Your Medical Report Is Ready!
                </h1>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(
                "Your report has been successfully analyzed. "
                "Click below to view your health insights."
            )

            if st.button("📄 View Report", use_container_width=True):

                st.session_state["show_report"] = True
                print("VIEW BUTTON CLICKED")
                print("SHOW REPORT AFTER CLICK:", st.session_state["show_report"])

                st.rerun()
                    
        #Show analysis only after successful generation
                
        if (
            st.session_state.get("analysis_file_key") == file_key
            and st.session_state.get("show_report", False)
            and st.session_state.get("medical_analysis")
        ):
            st.markdown("---")
                
            st.subheader("🧠 Medical Report Analysis")
                
            st.markdown(
                st.session_state["medical_analysis"]
            )
                
            st.markdown("---")
                
            if st.button("🌐 Translate to Hindi", use_container_width=True):
                
                with st.spinner("Translating your report into Hindi..."):
                    
                    hindi_analysis = translate_to_hindi(
                        st.session_state["medical_analysis"]
                    )
                
                st.session_state["hindi_analysis"] = hindi_analysis
                st.session_state["hindi_analysis_file_key"] = file_key
                
            if (
                st.session_state.get("hindi_analysis_file_key") == file_key
                and st.session_state.get("hindi_analysis")
            ):
                
                st.subheader("Medical Report Analysis (Hindi)")
                
                st.markdown(
                    st.session_state["hindi_analysis"]
                )
                    
        if not extracted_text.strip():
            st.warning(
                "Unable to read this report. Please upload a clearer file."
            )    
        scan_placeholder.empty()            
            
# ---------------- DISCLAIMER ----------------

st.html("""
<div class="footer">

    <h3>🧬 SehatScan AI</h3>

    Making medical information easier to understand.

    <br><br>

    ⚕️ SehatScan AI provides educational information and
    is not a substitute for professional medical advice.

    <br><br>

    © 2026 SehatScan AI | AI-Powered Healthcare Project

</div>
""")
