import streamlit as st
import pandas as pd

from qa_engine import CampusQASystem


st.set_page_config(page_title="Campus QA Studio", page_icon="\U0001F4D8", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

:root {
    --bg: #f8f6ef;
    --card: #fffdfa;
    --ink: #1d1b16;
    --muted: #6e675d;
    --brand: #ea580c;
    --accent: #0d9488;
    --edge: #e8ddce;
}

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
    color: var(--ink);
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #ffe8d4 0%, transparent 30%),
        radial-gradient(circle at 90% 20%, #d9f4ef 0%, transparent 35%),
        var(--bg);
}

.hero {
    background: linear-gradient(140deg, #fff6ec 0%, #ffffff 55%, #effaf8 100%);
    border: 1px solid var(--edge);
    border-radius: 18px;
    padding: 20px 24px;
    margin-bottom: 14px;
}

.hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    margin: 0;
    font-size: 2rem;
}

.hero p {
    margin: 6px 0 0;
    color: var(--muted);
}

.flow-wrap {
    display: grid;
    grid-template-columns: repeat(4, minmax(120px, 1fr));
    gap: 10px;
    margin: 8px 0 2px;
}

.flow-card {
    background: var(--card);
    border: 1px solid var(--edge);
    border-radius: 14px;
    padding: 10px 12px;
    min-height: 86px;
}

.flow-step {
    color: var(--brand);
    font-size: 0.74rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 5px;
}

.flow-title {
    font-weight: 800;
    font-size: 0.94rem;
}

.flow-sub {
    color: var(--muted);
    font-size: 0.82rem;
    margin-top: 4px;
}

.metric-box {
    background: var(--card);
    border: 1px solid var(--edge);
    border-radius: 14px;
    padding: 14px;
}

.metric-label {
    color: var(--muted);
    font-size: 0.82rem;
}

.metric-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.28rem;
    font-weight: 700;
}

.answer-box {
    background: linear-gradient(135deg, #fff0e3 0%, #ffffff 80%);
    border: 1px solid #ffd7bc;
    border-radius: 16px;
    padding: 16px;
}

mark {
    background-color: #fde68a;
    border-radius: 4px;
    padding: 0 2px;
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <h1>Campus QA Studio</h1>
  <p>Custom frontend for extractive Question Answering using a pretrained BERT-style model from Hugging Face.</p>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_system() -> CampusQASystem:
    return CampusQASystem()


qa_system = load_system()

with st.sidebar:
    st.header("Customization Panel")
    top_k = st.slider("Top token candidates to display", min_value=3, max_value=12, value=8)
    selected_demo = st.selectbox("Demo query", ["Custom"] + qa_system.demo_queries())
    show_full_context = st.toggle("Show full context with highlighted answer", value=True)
    use_custom_corpus = st.toggle("Use custom corpus text", value=False)

    if use_custom_corpus:
        custom_context = st.text_area(
            "Paste your corpus here",
            value=qa_system.context,
            height=260,
        )
        if st.button("Apply Custom Corpus"):
            qa_system.context = custom_context
            st.success("Custom corpus applied for this session.")

default_question = ""
if selected_demo != "Custom":
    default_question = selected_demo

st.markdown("### Ask A Question")
question = st.text_input(
    "Query",
    value=default_question,
    placeholder="Example: What is the minimum attendance required for exams?",
)

st.markdown(
    """
<div class="flow-wrap">
  <div class="flow-card"><div class="flow-step">Step 1</div><div class="flow-title">Input Pair</div><div class="flow-sub">Question + Context</div></div>
  <div class="flow-card"><div class="flow-step">Step 2</div><div class="flow-title">Tokenizer</div><div class="flow-sub">Build model tokens</div></div>
  <div class="flow-card"><div class="flow-step">Step 3</div><div class="flow-title">Span Heads</div><div class="flow-sub">Predict start/end</div></div>
  <div class="flow-card"><div class="flow-step">Step 4</div><div class="flow-title">Answer</div><div class="flow-sub">Decode best span</div></div>
</div>
""",
    unsafe_allow_html=True,
)

ask_clicked = st.button("Run QA Pipeline", type="primary", use_container_width=True)

if ask_clicked:
    if not question.strip():
        st.warning("Please enter a valid question.")
    else:
        with st.spinner("Running tokenizer, span prediction, and answer decoding..."):
            explanation = qa_system.explain(question, top_k=top_k)

        result = explanation.result
        st.markdown("### Output")
        st.markdown(
            f"""
<div class="answer-box">
  <div style="font-size:0.82rem; color:#6e675d; text-transform:uppercase; letter-spacing:0.04em;">Predicted Answer</div>
  <div style="font-size:1.6rem; font-weight:800; margin-top:4px;">{result.answer}</div>
</div>
""",
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(
            f"<div class='metric-box'><div class='metric-label'>Confidence</div><div class='metric-value'>{result.score:.4f}</div></div>",
            unsafe_allow_html=True,
        )
        m2.markdown(
            f"<div class='metric-box'><div class='metric-label'>Answer Start</div><div class='metric-value'>{result.start}</div></div>",
            unsafe_allow_html=True,
        )
        m3.markdown(
            f"<div class='metric-box'><div class='metric-label'>Answer End</div><div class='metric-value'>{result.end}</div></div>",
            unsafe_allow_html=True,
        )
        m4.markdown(
            f"<div class='metric-box'><div class='metric-label'>Input Tokens</div><div class='metric-value'>{explanation.input_token_count}</div></div>",
            unsafe_allow_html=True,
        )

        step_tab1, step_tab2, step_tab3 = st.tabs(
            ["Token Probabilities", "Highlighted Context", "Execution Notes"]
        )

        with step_tab1:
            st.subheader("Top Start Token Candidates")
            start_df = pd.DataFrame(
                {
                    "token": [item.token for item in explanation.top_start_tokens],
                    "char_start": [item.char_start for item in explanation.top_start_tokens],
                    "char_end": [item.char_end for item in explanation.top_start_tokens],
                    "probability": [round(item.probability, 5) for item in explanation.top_start_tokens],
                }
            )
            st.dataframe(start_df, use_container_width=True)

            st.subheader("Top End Token Candidates")
            end_df = pd.DataFrame(
                {
                    "token": [item.token for item in explanation.top_end_tokens],
                    "char_start": [item.char_start for item in explanation.top_end_tokens],
                    "char_end": [item.char_end for item in explanation.top_end_tokens],
                    "probability": [round(item.probability, 5) for item in explanation.top_end_tokens],
                }
            )
            st.dataframe(end_df, use_container_width=True)

        with step_tab2:
            if show_full_context:
                st.markdown(
                    "<div style='line-height:1.7; background:#fffdfa; border:1px solid #e8ddce; border-radius:12px; padding:12px;'>"
                    f"{explanation.highlighted_context}"
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                radius = 120
                left = max(result.start - radius, 0)
                right = min(result.end + radius, len(qa_system.context))
                snippet = qa_system.context[left:result.start]
                answer = qa_system.context[result.start:result.end]
                tail = qa_system.context[result.end:right]
                st.markdown(
                    f"<div style='line-height:1.7; background:#fffdfa; border:1px solid #e8ddce; border-radius:12px; padding:12px;'>{snippet}<mark>{answer}</mark>{tail}</div>",
                    unsafe_allow_html=True,
                )

        with step_tab3:
            st.write("1. Your question and corpus are packed into one transformer input.")
            st.write("2. The encoder computes contextual embeddings for every token.")
            st.write("3. Start and end heads assign probabilities to each context token.")
            st.write("4. The highest-scoring span is decoded as the answer text.")
            if explanation.context_window_used:
                st.warning(
                    "Context length exceeds model window. Only the first chunk is used in this run."
                )

st.markdown("---")
st.markdown("**Architecture:** Pretrained transformer encoder + QA span heads (extractive, not generative).")
