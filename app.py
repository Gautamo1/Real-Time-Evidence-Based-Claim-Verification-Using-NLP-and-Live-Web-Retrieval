import streamlit as st
import sys
sys.path.append('src')

from src.pipeline import verify_claim

# Page config
st.set_page_config(
    page_title="Claim Verifier",
    page_icon="🔍",
    layout="centered"
)

# Header
st.title("🔍 Real-Time Claim Verification")
st.caption("Evidence-Based Fake News Detection Using NLP & DistilBERT")

# Input
claim = st.text_area(
    "Enter a claim to verify:",
    placeholder="e.g. The Eiffel Tower is located in Paris.",
    height=100
)

col1, col2 = st.columns([1, 4])
with col1:
    verify_btn = st.button("Verify", type="primary", use_container_width=True)
with col2:
    st.caption("Retrieves live web evidence + Wikipedia, then classifies using DistilBERT")

# Verdict colors and icons
VERDICT_STYLE = {
    "SUPPORTS":         ("✅", "green",  "This claim is supported by evidence."),
    "REFUTES":          ("❌", "red",    "This claim is refuted by evidence."),
    "NOT ENOUGH INFO":  ("⚠️", "orange", "Not enough evidence to verify this claim."),
}

if verify_btn and claim.strip():
    with st.spinner("Retrieving evidence and verifying..."):
        result = verify_claim(claim.strip())

    icon, color, description = VERDICT_STYLE.get(
        result['verdict'], ("❓", "gray", "Unknown verdict.")
    )

    # Verdict box
    st.markdown("---")
    st.markdown(f"## {icon} Verdict: :{color}[{result['verdict']}]")
    st.markdown(f"*{description}*")

    # Confidence bar
    st.metric("Confidence", f"{result['confidence']*100:.1f}%")
    st.progress(result['confidence'])

    # Evidence
    st.markdown("---")
    st.subheader("📄 Evidence Used")

    if result['evidence']:
        for i, (text, source) in enumerate(
            zip(result['evidence'], result['sources']), 1
        ):
            with st.expander(f"Evidence {i} — {source.get('source', 'Unknown source')}"):
                st.write(text)
                if source.get('url'):
                    st.markdown(f"[🔗 Read full article]({source['url']})")
                if source.get('title'):
                    st.caption(f"Source: {source['title']}")
    else:
        st.warning("No evidence retrieved. Verdict based on claim text only.")

    # Model info
    st.markdown("---")
    st.caption(f"Model: {result['model_used']} | Evidence pieces: {len(result['evidence'])}")

elif verify_btn and not claim.strip():
    st.warning("Please enter a claim first.")

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    This system verifies claims using:
    - **Live web search** (Serper API)
    - **Wikipedia** (live API)
    - **Sentence-BERT** for evidence ranking
    - **DistilBERT** fine-tuned on FEVER dataset
    """)

    st.header("Model Performance")
    st.markdown("""
    | Model | Accuracy | Macro F1 |
    |---|---|---|
    | TF-IDF + LR | 75.1% | 0.75 |
    | TF-IDF + SVM | 74.9% | 0.73 |
    | **DistilBERT** | **94%** | **0.94** |
    """)

    st.header("Try these claims")
    examples = [
        "The Eiffel Tower is located in Paris.",
        "The Great Wall of China is in France.",
        "Albert Einstein developed the theory of relativity.",
        "Python was created in 1991.",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state['claim'] = ex