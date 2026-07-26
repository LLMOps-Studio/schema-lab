import streamlit as st

from schema_lab.extraction.agent import CVExtractionAgent

# Shared UI styling from llmops-common (if available)
try:
    from llmops_common.ui.streamlit_helpers import inject_theme
except ImportError:
    inject_theme = None

# 1. Page Configurations
st.set_page_config(page_title="Schema Lab", page_icon="🧪", layout="wide")

# Apply central theme (Orange for Schema Lab)
if inject_theme:
    inject_theme("schema_lab")
else:
    st.markdown("<style>:root {--accent: #F97316;}</style>", unsafe_allow_html=True)


# Initialize Core Services
@st.cache_resource
def get_agent():
    return CVExtractionAgent()


agent = get_agent()

# 2. Header Block
st.title("🧪 Schema Lab")
st.markdown("### Structured Output Reliability & Schema Drift Detection")
st.info(
    "Extracting structured JSON from unstructured text using strict Pydantic guardrails."
)

# 3. Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    st.markdown("---")

    st.markdown("### Observability Links")
    st.markdown("[📊 Open Grafana Dashboard](http://localhost:3000)")
    st.markdown("[📈 Open MLflow Metrics](http://localhost:5000)")
    st.markdown("[📡 Prometheus Endpoint](http://localhost:8080/metrics)")

    st.markdown("---")
    st.caption(
        "Schema Lab enforces strict output parsing. If the LLM drifts from the expected JSON structure, a ValidationError is caught and logged."
    )

# 4. Main Panel - Interactive Extraction Sandbox
st.subheader("📝 Live CV JSON Extraction")

col_input, col_output = st.columns([1, 1])

with col_input:
    st.markdown("#### Input: Unstructured CV Text")
    sample_text = """John Doe
Software Engineer with 8 years of experience building scalable ML pipelines.
Skills: Python, TensorFlow, Kubernetes, AWS, SQL.
Education: BSc Computer Science from MIT."""

    user_input = st.text_area(
        "Paste Resume/CV Text here:", value=sample_text, height=300
    )

    extract_btn = st.button("Extract & Validate JSON", use_container_width=True)

with col_output:
    st.markdown("#### Output: Validated JSON")

    if extract_btn and user_input:
        with st.spinner(
            "LLM is extracting and formatting data. Applying Pydantic validation..."
        ):
            try:
                # Execute the LangChain extraction
                result = agent.extract(user_input)

                st.success("✅ Extraction Successful! No Schema Drift Detected.")

                # Display the validated Pydantic model as formatted JSON
                st.json(result.model_dump())

            # If extraction fails (e.g. missing field, hallucination), show the
            # drift in the UI rather than crashing the Streamlit session.
            except Exception as e:  # noqa: BLE001
                st.error("❌ Schema Drift Detected! Extraction Failed.")

                with st.expander("View Error Details", expanded=True):
                    st.code(str(e), language="python")
    elif not extract_btn:
        st.caption(
            "Awaiting extraction trigger. Paste text on the left and click the button."
        )
