import os
import streamlit as st
import numpy as np
import re
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from recycling_guide import RECYCLING_GUIDE
from database import init_db, get_or_create_user, add_points, get_user_stats, get_leaderboard, get_class_counts, reset_user_points, delete_user
from carbon_estimator import estimate_impact, total_impact_from_counts, format_co2e

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(
    page_title="EcoSortAI | E-Waste Classifier",
    page_icon="♻️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ---------------------------
# Custom CSS Styling
# ---------------------------
st.markdown("""
    <style>
        html, body, [class*="css"] {
            font-family: 'Segoe UI', sans-serif;
        }
        .hero-title {
            font-size: 2.7rem;
            font-weight: 800;
            background: linear-gradient(90deg, #1B5E20, #0E7C61);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 2px;
        }
        .hero-tagline {
            font-size: 0.9rem;
            font-weight: 700;
            color: #0E7C61;
            letter-spacing: 1px;
            text-transform: uppercase;
            margin-bottom: 12px;
        }
        .hero-desc {
            font-size: 1.02rem;
            color: #3D3D3D;
            line-height: 1.55;
            margin-bottom: 4px;
        }
        .scope-note {
            font-size: 0.85rem;
            color: #6B6B6B;
            background-color: #F5F5F5;
            border-radius: 8px;
            padding: 8px 14px;
            margin-top: 10px;
            display: inline-block;
        }
        .result-card {
            background: #F3FAF6;
            border: 1px solid #D8ECE2;
            border-left: 6px solid #1B5E20;
            border-radius: 12px;
            padding: 20px 24px;
            margin-top: 16px;
            margin-bottom: 16px;
        }
        .result-label {
            font-size: 0.8rem;
            color: #7A7A7A;
            text-transform: uppercase;
            letter-spacing: 1.2px;
            font-weight: 600;
        }
        .result-class {
            font-size: 1.9rem;
            font-weight: 800;
            color: #1B5E20;
        }
        .hazard-badge {
            display: inline-block;
            padding: 4px 14px;
            border-radius: 20px;
            font-size: 0.78rem;
            font-weight: 700;
            color: white;
            margin-left: 10px;
            vertical-align: middle;
        }
        .hazard-High { background-color: #C1272D; }
        .hazard-Medium { background-color: #E08E00; }
        .hazard-Low { background-color: #2E8B57; }
        .points-badge {
            background: linear-gradient(90deg, #1B5E20, #0E7C61);
            color: white;
            padding: 12px 18px;
            border-radius: 10px;
            font-weight: 700;
            font-size: 1.05rem;
            text-align: center;
            margin-top: 12px;
        }
        .uncertain-box {
            background-color: #FFF4E5;
            border: 1px solid #FFD9A0;
            border-radius: 10px;
            padding: 14px 18px;
            color: #8A5A00;
            font-size: 0.95rem;
        }
        .verify-question {
            font-size: 1.05rem;
            font-weight: 600;
            color: #2C2C2C;
            margin-top: 10px;
            margin-bottom: 8px;
        }
        .score-box {
            background: #EAF5EE;
            border: 1px solid #CBE7D5;
            border-radius: 14px;
            padding: 20px;
            text-align: center;
        }
        .score-number {
            font-size: 2.5rem;
            font-weight: 800;
            color: #1B5E20;
        }
        .impact-card {
            background: #F1F7FB;
            border: 1px solid #D3E6F3;
            border-left: 6px solid #1E6FA8;
            border-radius: 12px;
            padding: 16px 22px;
            margin-top: 14px;
        }
        .impact-card, .impact-card div, .impact-card span { color: #1F3A4D !important; }
        .impact-value { font-size: 1.6rem; font-weight: 800; color: #1E6FA8 !important; }
        .impact-note { font-size: 0.8rem; color: #5B6B76 !important; margin-top: 6px; }
        .leaderboard-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 12px;
            border-radius: 8px;
            margin-bottom: 6px;
            font-size: 0.9rem;
            background-color: #EAF5EE;
            color: #1B3A2A !important;
            border: 1px solid #CBE7D5;
        }
        .leaderboard-row span {
            color: #1B3A2A !important;
        }
        .leaderboard-row.me {
            background-color: #1B5E20;
            border-color: #1B5E20;
            font-weight: 700;
        }
        .leaderboard-row.me span {
            color: #FFFFFF !important;
        }
        .leaderboard-empty {
            font-size: 0.85rem;
            color: #6B6B6B;
        }
        .dev-footer {
            margin-top: 36px;
            padding: 20px 26px;
            background: linear-gradient(120deg, #163D2E, #1B5E20);
            border-radius: 14px;
            color: #EAF5EE;
            text-align: center;
        }
        .dev-footer .dev-name {
            font-size: 1.1rem;
            font-weight: 700;
            margin-bottom: 2px;
        }
        .dev-footer .dev-dept {
            font-size: 0.92rem;
            font-weight: 600;
            color: #B9F0D3;
            margin-bottom: 4px;
        }
        .dev-footer .dev-role {
            font-size: 0.82rem;
            opacity: 0.8;
            margin-bottom: 8px;
        }
        .dev-footer a {
            color: #B9F0D3;
            font-weight: 600;
            text-decoration: none;
            border-bottom: 1px solid rgba(185, 240, 211, 0.5);
        }
        footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ---------------------------
# Initialize Database
# ---------------------------
init_db()

# ---------------------------
# Load Model (cached)
# ---------------------------
@st.cache_resource
def load_ewaste_model():
    model_path = os.path.join(os.path.dirname(__file__), "..", "model", "ewaste_classifier.keras")
    return load_model(model_path)

model = load_ewaste_model()

CLASS_NAMES = ['Battery', 'Keyboard', 'Microwave', 'Mobile', 'Mouse',
               'PCB', 'Player', 'Printer', 'Television', 'Washing Machine']

IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 70

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# ---------------------------
# Session State Defaults
# ---------------------------
defaults = {
    "user_email": None,
    "user_name": None,
    "total_points": 0,
    "items_sorted": 0,
    "uploader_key": 0,
    "feedback_stage": None,
    "corrected_class": None
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

def reset_upload():
    st.session_state.uploader_key += 1
    st.session_state.feedback_stage = None
    st.session_state.corrected_class = None

def do_reset_points():
    reset_user_points(st.session_state.user_email)
    st.session_state.total_points = 0
    st.session_state.items_sorted = 0
    st.session_state.confirm_reset = False

def do_delete_account():
    delete_user(st.session_state.user_email)
    st.session_state.user_email = None
    st.session_state.user_name = None
    st.session_state.total_points = 0
    st.session_state.items_sorted = 0
    st.session_state.confirm_delete_email = ""

# ---------------------------
# LOGIN GATE — must enter email before using the app
# ---------------------------
if st.session_state.user_email is None:
    st.markdown('<div class="hero-title">♻️ EcoSortAI</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-tagline">Smart Recycling · Powered by AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-desc">Enter your name and email to track your Eco-Points across visits. '
        'Your progress is saved permanently — come back anytime and pick up where you left off.</div>',
        unsafe_allow_html=True
    )
    st.markdown("---")

    name_input = st.text_input("🙋 Your Name")
    email_input = st.text_input("📧 Your Email")

    if st.button("Continue", use_container_width=True):
        name_clean = name_input.strip()
        email_clean = email_input.strip().lower()

        if not name_clean:
            st.error("Please enter your name.")
        elif not EMAIL_PATTERN.match(email_clean):
            st.error("Please enter a valid email address (e.g. name@example.com).")
        else:
            total_points, items_sorted, stored_name = get_or_create_user(email_clean, name_clean)
            st.session_state.user_email = email_clean
            st.session_state.user_name = stored_name
            st.session_state.total_points = total_points
            st.session_state.items_sorted = items_sorted
            st.rerun()

    st.stop()

# ---------------------------
# Sidebar
# ---------------------------
with st.sidebar:
    st.caption(f"Signed in as **{st.session_state.user_name}**")
    if st.button("Switch account"):
        st.session_state.user_email = None
        st.session_state.user_name = None
        st.rerun()

    st.markdown("### 🏆 Your Impact")
    st.markdown(f"""
        <div class="score-box">
            <div class="score-number">{st.session_state.total_points}</div>
            <div style="color:#4A4A4A; font-size:0.9rem;">Eco-Points Earned</div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.metric("Items Sorted", st.session_state.items_sorted)
    total_co2 = total_impact_from_counts(get_class_counts(st.session_state.user_email))
    st.metric("CO\u2082e Avoided (est.)", format_co2e(total_co2),
              help="Counts only Keyboard, Mouse, Mobile, Printer and Television, the item types with a verified EPA match.")

    st.markdown("---")
    st.markdown("#### 🎖️ Badge Progress")
    badges = [
        ("🥉 Bronze Sorter", 100),
        ("🥈 Silver Sorter", 300),
        ("🥇 Gold Sorter", 600),
        ("🌟 Eco Champion", 1000)
    ]
    for name, threshold in badges:
        status = "✅" if st.session_state.total_points >= threshold else "🔒"
        st.write(f"{status} {name} — {threshold} pts")

    st.markdown("---")
    st.markdown("#### 🏅 Leaderboard (Top 5)")
    leaderboard = get_leaderboard(5)
    if not leaderboard:
        st.markdown('<div class="leaderboard-empty">No scores yet — be the first!</div>', unsafe_allow_html=True)
    for rank, row in enumerate(leaderboard, start=1):
        is_me = "me" if row["email"] == st.session_state.user_email else ""
        display_name = row["name"] if row["name"] else row["email"].split("@")[0]
        st.markdown(f"""
            <div class="leaderboard-row {is_me}">
                <span>#{rank} {display_name}</span>
                <span>{row['total_points']} pts</span>
            </div>
        """, unsafe_allow_html=True)

# ---------------------------
# Account Settings (users can reset or delete only their own data)
# ---------------------------
with st.sidebar:
    st.markdown("---")
    with st.expander("⚙️ Account settings"):
        st.caption("These actions affect only your own data.")

        st.markdown("**Reset my points**")
        confirm_reset = st.checkbox(
            "I understand this sets my points and history to zero.",
            key="confirm_reset"
        )
        st.button("Reset points", disabled=not confirm_reset,
                  on_click=do_reset_points, use_container_width=True)

        st.markdown("**Delete my account**")
        typed_email = st.text_input("Type your email to confirm", key="confirm_delete_email")
        can_delete = typed_email.strip().lower() == st.session_state.user_email
        st.button("Delete account permanently", disabled=not can_delete,
                  on_click=do_delete_account, use_container_width=True)

# ---------------------------
# Hero Header
# ---------------------------
st.markdown('<div class="hero-title">♻️ EcoSortAI</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-tagline">Smart Recycling · Powered by AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-desc">Snap a photo of any electronic waste — our AI instantly identifies it '
    'and shows you exactly how to dispose of it safely. Confirmed identifications earn you '
    'Eco-Points on your way to becoming an Eco Champion.</div>',
    unsafe_allow_html=True
)
st.markdown(
    f'<div class="scope-note">📋 Currently recognizes: {", ".join(CLASS_NAMES)}</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# ---------------------------
# Image Upload
# ---------------------------
uploaded_file = st.file_uploader(
    "Upload an image of your e-waste item (JPG / PNG)",
    type=["jpg", "jpeg", "png"],
    key=f"uploader_{st.session_state.uploader_key}"
)

if uploaded_file is not None:
    col1, col2 = st.columns([1, 1.3])

    with col1:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)
        st.button("📤 Upload a Different Image", on_click=reset_upload, use_container_width=True)

    with st.spinner("Analyzing with AI..."):
        img_resized = image.resize(IMG_SIZE)
        img_array = np.array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        predictions = model.predict(img_array, verbose=0)[0]
        predicted_index = np.argmax(predictions)
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = predictions[predicted_index] * 100

    is_uncertain = confidence < CONFIDENCE_THRESHOLD

    with col2:
        guide_preview = RECYCLING_GUIDE.get(predicted_class)
        st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Our AI Thinks This Is</div>
                <div class="result-class">
                    {predicted_class}
                    <span class="hazard-badge hazard-{guide_preview['hazard_level']}">{guide_preview['hazard_level']} Risk</span>
                </div>
                <div style="margin-top:6px; color:#555;">
                    Confidence: <strong>{confidence:.1f}%</strong>
                </div>
            </div>
        """, unsafe_allow_html=True)
        st.progress(min(int(confidence), 100))

    if is_uncertain:
        st.markdown("""
            <div class="uncertain-box">
                ⚠️ <strong>Low confidence result.</strong> The photo may not clearly show a supported
                e-waste item, or the item isn't one of the 10 categories this app recognizes. Please
                check the identification carefully below.
            </div>
        """, unsafe_allow_html=True)

    upload_key = f"awarded_{uploaded_file.name}_{uploaded_file.size}"

    if st.session_state.feedback_stage is None:
        st.markdown(
            f'<div class="verify-question">You uploaded this photo yourself — '
            f'is it actually a <u>{predicted_class}</u>?</div>',
            unsafe_allow_html=True
        )
        st.caption("Just compare it with the item you actually photographed — no technical knowledge needed.")

        fb_col1, fb_col2 = st.columns(2)
        with fb_col1:
            if st.button(f"✅ Yes, it really is a {predicted_class}", use_container_width=True):
                if upload_key not in st.session_state:
                    add_points(st.session_state.user_email, guide_preview["points"],
                               predicted_class, was_ai_correct=True, confidence=confidence)
                    st.session_state.total_points, st.session_state.items_sorted = get_user_stats(st.session_state.user_email)
                    st.session_state[upload_key] = True
                st.session_state.feedback_stage = "confirmed"
                st.rerun()
        with fb_col2:
            if st.button("❌ No, it's something else", use_container_width=True):
                st.session_state.feedback_stage = "asking_correction"
                st.rerun()

    elif st.session_state.feedback_stage == "asking_correction":
        st.markdown('<div class="verify-question">No problem — what is it actually?</div>', unsafe_allow_html=True)
        correct_choice = st.selectbox(
            "Select the correct category, or tell us if it's not e-waste at all:",
            options=CLASS_NAMES + ["🚫 Not an e-waste item (e.g. a person, animal, or unrelated object)"],
            index=None,
            placeholder="Choose an option..."
        )
        if correct_choice:
            if st.button("Confirm", use_container_width=True):
                if correct_choice.startswith("🚫"):
                    st.session_state.feedback_stage = "not_ewaste"
                else:
                    st.session_state.corrected_class = correct_choice
                    if upload_key not in st.session_state:
                        corrected_guide = RECYCLING_GUIDE[correct_choice]
                        add_points(st.session_state.user_email, corrected_guide["points"],
                                   correct_choice, was_ai_correct=False, confidence=confidence)
                        st.session_state.total_points, st.session_state.items_sorted = get_user_stats(st.session_state.user_email)
                        st.session_state[upload_key] = True
                    st.session_state.feedback_stage = "corrected"
                st.rerun()

    if st.session_state.feedback_stage in ("confirmed", "corrected"):
        final_class = (
            predicted_class if st.session_state.feedback_stage == "confirmed"
            else st.session_state.corrected_class
        )
        final_guide = RECYCLING_GUIDE[final_class]

        if st.session_state.feedback_stage == "corrected":
            st.info(f"Thanks for the correction! Here's the guide for **{final_class}**.")

        st.markdown("### ℹ️ About This Item")
        st.write(final_guide["info"])

        st.markdown("### 🔧 How To Recycle It Properly")
        for step in final_guide["steps"]:
            st.markdown(f"- {step}")

        st.markdown(f"""
            <div class="points-badge">
                🎉 +{final_guide['points']} Eco-Points Earned!
            </div>
        """, unsafe_allow_html=True)

        impact = estimate_impact(final_class)
        if impact["estimated"]:
            st.markdown(f"""
                <div class="impact-card">
                    <div style="font-size:0.8rem; text-transform:uppercase; letter-spacing:1.2px; font-weight:600;">
                        🌍 Estimated Climate Benefit
                    </div>
                    <div class="impact-value">{format_co2e(impact['co2e_saved_kg'])}</div>
                    <div>saved by recycling this item instead of sending it to landfill</div>
                    <div class="impact-note">
                        Based on EPA WARM category "{impact['warm_category']}" and an average weight of
                        {impact['weight_kg']} kg ({impact['unu_key']}). Greenhouse-gas estimate only; an
                        order-of-magnitude figure, not a measurement.
                    </div>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="impact-card">
                    <div style="font-size:0.8rem; text-transform:uppercase; letter-spacing:1.2px; font-weight:600;">
                        🌍 Climate Benefit
                    </div>
                    <div>Not estimated for this item type.</div>
                    <div class="impact-note">
                        No matching EPA WARM category exists for {final_class}, so we don't show a number
                        rather than guess one. Recycling it properly still keeps hazardous materials out of landfill.
                    </div>
                </div>
            """, unsafe_allow_html=True)

    elif st.session_state.feedback_stage == "not_ewaste":
        st.warning(
            "Got it — this doesn't look like e-waste at all! EcoSortAI currently only recognizes "
            "the 10 categories listed above. No points are awarded, but thanks for helping us "
            "understand the model's limits. Try uploading a photo of an actual e-waste item instead."
        )

else:
    st.info("👆 Upload a photo above to identify your e-waste item and get recycling guidance.")

# ---------------------------
# Developer Footer
# ---------------------------
st.markdown("""
    <div class="dev-footer">
        <div class="dev-name">Developed by MD Sumon Rayhan</div>
        <div class="dev-dept">Department of Information and Communication Engineering (ICE)</div>
        <div class="dev-role">Creator of EcoSortAI &nbsp;|&nbsp; Academic Project</div>
        <a href="mailto:sumonrayhan01926@gmail.com">sumonrayhan01926@gmail.com</a>
    </div>
""", unsafe_allow_html=True)