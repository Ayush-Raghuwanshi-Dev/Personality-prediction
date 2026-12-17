from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "personality_model.pkl"
SCALER_PATH = ROOT / "scaler.pkl"

CLASS_LABELS = {
    0: "Ambivert",
    1: "Extrovert",
    2: "Introvert",
}

CLASS_DETAILS = {
    "Introvert": {
        "color": "#78c8cf",
        "summary": "You may recharge through quiet time and prefer more intentional social settings.",
    },
    "Ambivert": {
        "color": "#e9bd73",
        "summary": "You may find a comfortable balance between social time and time to yourself.",
    },
    "Extrovert": {
        "color": "#e99479",
        "summary": "You may feel energized by interaction and enjoy lively, shared experiences.",
    },
}

FEATURE_GROUPS = {
    "Social energy": {
        "description": "How you feel in groups, at parties, and on your own.",
        "features": {
            "social_energy": ("Social energy", "How energized you feel around other people."),
            "alone_time_preference": ("Time to yourself", "How much you enjoy quiet time alone."),
            "group_comfort": ("Group comfort", "How comfortable you feel in a group setting."),
            "party_liking": ("Enjoying parties", "How much you enjoy parties and lively gatherings."),
            "online_social_usage": ("Online socializing", "How much you enjoy social interaction online."),
        },
    },
    "Communication & connection": {
        "description": "How you communicate, listen, and work with other people.",
        "features": {
            "talkativeness": ("Talkativeness", "How much you enjoy expressing yourself in conversation."),
            "public_speaking_comfort": (
                "Public speaking",
                "How comfortable you feel speaking in front of a group.",
            ),
            "listening_skill": ("Listening", "How naturally you listen closely to others."),
            "empathy": ("Empathy", "How easily you recognize and respond to others' feelings."),
            "friendliness": ("Friendliness", "How readily you connect warmly with new people."),
            "work_style_collaborative": (
                "Collaborative work",
                "How much you prefer working together rather than independently.",
            ),
        },
    },
    "Thinking & curiosity": {
        "description": "Your interest in reflection, ideas, and learning.",
        "features": {
            "deep_reflection": ("Deep reflection", "How often you think carefully about ideas and experiences."),
            "curiosity": ("Curiosity", "How strongly you enjoy exploring unfamiliar topics."),
            "reading_habit": ("Reading", "How much you enjoy reading in your free time."),
            "decision_speed": ("Decision pace", "How quickly you tend to make decisions."),
        },
    },
    "Drive & exploration": {
        "description": "How much you enjoy leading, taking risks, and trying new things.",
        "features": {
            "leadership": ("Taking the lead", "How comfortable you feel guiding a group."),
            "risk_taking": ("Taking risks", "How willing you are to take a chance on something new."),
            "excitement_seeking": ("Seeking excitement", "How much you enjoy energetic, stimulating experiences."),
            "adventurousness": ("Adventurousness", "How eager you are to explore unfamiliar experiences."),
            "travel_desire": ("Travel", "How much you want to explore new places."),
            "sports_interest": ("Sports", "How interested you are in sports and active recreation."),
            "gadget_usage": ("New technology", "How much you enjoy using new gadgets and technology."),
        },
    },
    "Habits & organization": {
        "description": "How you plan your days and approach routines.",
        "features": {
            "organization": ("Organization", "How naturally you keep things organized."),
            "routine_preference": ("Routine", "How much you prefer predictable routines."),
            "planning": ("Planning ahead", "How often you like to plan before taking action."),
            "spontaneity": ("Spontaneity", "How much you enjoy making plans in the moment."),
        },
    },
}


st.set_page_config(
    page_title="Personality Compass",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #e9edf4;
        --muted: #9da8bb;
        --panel: #151d2b;
        --panel-soft: #1a2434;
        --line: rgba(180, 198, 222, .12);
        --accent: #9cafff;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 10% 0%, rgba(87, 107, 181, .16), transparent 34rem),
            radial-gradient(ellipse at 100% 20%, rgba(73, 147, 151, .10), transparent 30rem),
            #0d1420;
        color: var(--ink);
        font-family: 'Segoe UI', sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: rgba(17, 25, 38, .92);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 4rem; }
    h1, h2, h3 { font-family: 'Segoe UI', sans-serif; letter-spacing: -.035em; color: var(--ink); }
    p, label, .stCaption { color: var(--muted); }
    [data-testid="stMarkdownContainer"] p { line-height: 1.65; }
    [data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--ink); font-family: 'Segoe UI', sans-serif; }
    [data-testid="stExpander"] {
        background: rgba(21, 29, 43, .76);
        border: 1px solid var(--line);
        border-radius: 16px;
    }
    [data-testid="stSlider"] { padding: .1rem 0 .45rem; }
    [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p { color: #d3dae7; }
    .stButton > button, [data-testid="stFormSubmitButton"] > button {
        border: 0;
        border-radius: 12px;
        color: #101725;
        background: linear-gradient(110deg, #b5c3ff, #8ed4d3);
        font-weight: 700;
        padding: .72rem 1.15rem;
        min-height: 3rem;
        transition: transform .18s ease, filter .18s ease;
    }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
        color: #101725;
        filter: brightness(1.06);
        transform: translateY(-1px);
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.2rem 2.4rem;
        margin: .25rem 0 1.5rem;
        border: 1px solid var(--line);
        border-radius: 24px;
        background: linear-gradient(120deg, rgba(28, 40, 60, .98), rgba(22, 38, 48, .94));
    }
    .hero:after {
        content: '';
        position: absolute;
        width: 250px;
        height: 250px;
        right: -65px;
        top: -105px;
        border: 1px solid rgba(181, 195, 255, .18);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(181, 195, 255, .025), 0 0 0 58px rgba(181, 195, 255, .02);
    }
    .eyebrow {
        color: #aebeff;
        text-transform: uppercase;
        letter-spacing: .16em;
        font-size: .72rem;
        font-weight: 700;
        margin-bottom: .65rem;
    }
    .hero h1 { font-size: clamp(2.2rem, 5vw, 3.5rem); margin: 0; line-height: 1.1; }
    .hero p { color: #b6c1d2; max-width: 650px; margin: .9rem 0 0; font-size: 1.04rem; }
    .section-kicker {
        color: #aebeff;
        font-size: .73rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
        margin: .4rem 0 .4rem;
    }
    .result-card {
        border: 1px solid var(--line);
        border-radius: 22px;
        padding: 1.65rem 1.8rem;
        background: linear-gradient(135deg, rgba(27, 38, 55, .98), rgba(22, 31, 45, .96));
        margin: .5rem 0 1.25rem;
    }
    .result-label { color: var(--muted); font-size: .83rem; text-transform: uppercase; letter-spacing: .13em; }
    .result-name {
        margin: .3rem 0 .5rem;
        font: 800 2.2rem 'Segoe UI', sans-serif;
        letter-spacing: -.045em;
    }
    .result-summary { margin: 0; color: #c1cada; max-width: 700px; }
    .score-row { margin: .85rem 0 1rem; }
    .score-title { display: flex; justify-content: space-between; gap: 1rem; margin-bottom: .4rem; color: #dce3ee; }
    .score-track { width: 100%; height: 8px; background: #273346; border-radius: 99px; overflow: hidden; }
    .score-fill { height: 100%; border-radius: inherit; }
    .sidebar-mark {
        font: 800 1.2rem 'Segoe UI', sans-serif;
        letter-spacing: -.04em;
        color: #e7ecf6;
        margin: .15rem 0 1.5rem;
    }
    .sidebar-mark span { color: #aebeff; }
    .sidebar-note {
        border: 1px solid var(--line);
        background: rgba(27, 38, 55, .7);
        border-radius: 14px;
        padding: .95rem;
        color: #aeb9ca;
        font-size: .86rem;
        line-height: 1.6;
    }
    .fine-print { color: #8d99ad; font-size: .82rem; line-height: 1.6; }
    hr { border-color: var(--line); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    '<div class="sidebar-mark">PERSONALITY <span>COMPASS</span></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown("### A little about this tool")
st.sidebar.markdown(
    """
    A lightweight way to explore how your self-ratings relate to three broad
    personality patterns.

    **26 traits** · **3 possible profiles**
    """
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div class="sidebar-note">
    <strong>Made for reflection</strong><br>
    This model was trained on synthetic data. Its result is an educational
    estimate, not a diagnosis or a definitive description of you.
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    '<p class="fine-print">Your ratings are used only to calculate a result in this app.</p>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">A self-discovery snapshot</div>
      <h1>Find your social rhythm.</h1>
      <p>
        Rate a few everyday tendencies and see which personality pattern
        your answers most closely resemble. There are no right or wrong answers.
      </p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-kicker">Your reflection</div>', unsafe_allow_html=True)
st.markdown("### How much does each statement sound like you?")
st.caption("Use the full 0–10 scale. Go with your first instinct; your answers are not saved.")

with st.form("personality_assessment"):
    answers: dict[str, float] = {}

    for group_name, group in FEATURE_GROUPS.items():
        with st.expander(group_name, expanded=group_name == "Social energy"):
            st.caption(group["description"])
            feature_items = list(group["features"].items())
            columns = st.columns(2)
            for index, (feature, (label, help_text)) in enumerate(feature_items):
                with columns[index % 2]:
                    answers[feature] = st.slider(
                        label,
                        min_value=0.0,
                        max_value=10.0,
                        value=5.0,
                        step=0.5,
                        help=help_text,
                        key=f"trait_{feature}",
                    )

    submitted = st.form_submit_button(
        "Reveal my snapshot",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if not MODEL_PATH.is_file() or not SCALER_PATH.is_file():
        missing = [
            path.name
            for path in (MODEL_PATH, SCALER_PATH)
            if not path.is_file()
        ]
        st.error(f"Could not find the model file(s): {', '.join(missing)}.")
    else:
        with MODEL_PATH.open("rb") as model_file:
            model = pickle.load(model_file)
        with SCALER_PATH.open("rb") as scaler_file:
            scaler = pickle.load(scaler_file)

        model_features = list(scaler.feature_names_in_)
        missing_answers = [feature for feature in model_features if feature not in answers]
        if missing_answers:
            st.error(
                "The assessment is missing model inputs: "
                + ", ".join(missing_answers)
            )
        else:
            input_frame = pd.DataFrame(
                [[answers[feature] for feature in model_features]],
                columns=model_features,
            )
            scaled_input = scaler.transform(input_frame)
            predicted_class = int(model.predict(scaled_input)[0])
            predicted_label = CLASS_LABELS.get(predicted_class)

            if predicted_label is None:
                st.error(f"The model returned an unknown class: {predicted_class}.")
            else:
                model_scores = {
                    CLASS_LABELS[int(class_id)]: float(score)
                    for class_id, score in zip(
                        model.classes_,
                        model.predict_proba(scaled_input)[0],
                    )
                }
                st.session_state["personality_result"] = {
                    "label": predicted_label,
                    "scores": model_scores,
                }

result = st.session_state.get("personality_result")
if result:
    predicted_label = result["label"]
    details = CLASS_DETAILS[predicted_label]
    score_percent = result["scores"][predicted_label] * 100

    st.markdown("---")
    st.markdown('<div class="section-kicker">Your snapshot</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-label">Your closest match</div>
          <div class="result-name" style="color: {details['color']}">{predicted_label}</div>
          <p class="result-summary">{details['summary']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric, explanation = st.columns([1, 2])
    with metric:
        st.metric("Top model score", f"{score_percent:.1f}%")
    with explanation:
        st.markdown(
            """
            <div class="sidebar-note">
            Scores show how the model distributes its prediction across the
            available patterns. They are not a measure of certainty or a
            scientific personality score.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### How the model saw your answers")
    for label, score in sorted(
        result["scores"].items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        color = CLASS_DETAILS[label]["color"]
        st.markdown(
            f"""
            <div class="score-row">
              <div class="score-title"><span>{label}</span><span>{score * 100:.1f}%</span></div>
              <div class="score-track">
                <div class="score-fill" style="width: {score * 100:.1f}%; background: {color};"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<p class="fine-print">Personality is nuanced and can change with context. '
        'Use this snapshot as a conversation starter, not a label.</p>',
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown(
    '<p class="fine-print">Personality Compass · A synthetic-data demo for self-reflection.</p>',
    unsafe_allow_html=True,
)