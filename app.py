import time
from datetime import datetime

import streamlit as st

from agents import build_search_agent, build_reader_agent, writer_chain, critic_chain

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Multi-Agent AI Research System",
    page_icon="🔬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    .step-caption {color: #888; font-size: 0.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def to_text(content) -> str:
    """Normalise LLM output (str, list of blocks, or message object) to plain text."""
    if content is None:
        return ""
    if hasattr(content, "content"):  # AIMessage etc.
        content = content.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def run_pipeline_with_ui(topic: str) -> dict:
    """Same steps as pipeline.py, but with live progress updates in Streamlit."""
    state = {}
    timings = {}

    with st.status("Running research pipeline...", expanded=True) as status:
        # Step 1 - Search agent
        st.write("🔎 **Step 1/4** - Search agent is finding information...")
        t = time.time()
        search_agent = build_search_agent()
        search_result = search_agent.invoke(
            {"messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]}
        )
        state["search_results"] = to_text(search_result["messages"][-1].content)
        timings["Search"] = time.time() - t
        st.write(f"✅ Search complete ({timings['Search']:.1f}s)")

        # Step 2 - Reader agent
        st.write("📖 **Step 2/4** - Reader agent is scraping the top resource...")
        t = time.time()
        reader_agent = build_reader_agent()
        reader_result = reader_agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        f"Based on the following search results about '{topic}', "
                        f"Pick the most relevant URL and scrape it for deeper content.\n\n"
                        f"Search Results:\n{state['search_results'][:800]}",
                    )
                ]
            }
        )
        state["scraped_content"] = to_text(reader_result["messages"][-1].content)
        timings["Reader"] = time.time() - t
        st.write(f"✅ Scraping complete ({timings['Reader']:.1f}s)")

        # Step 3 - Writer
        st.write("✍️ **Step 3/4** - Writer is drafting the report...")
        t = time.time()
        research_combined = (
            f"Search Results : \n {state['search_results']}\n\n"
            f"Detailed Scraped Content : \n {state['scraped_content']}"
        )
        state["report"] = to_text(
            writer_chain.invoke({"topic": topic, "research": research_combined})
        )
        timings["Writer"] = time.time() - t
        st.write(f"✅ Report drafted ({timings['Writer']:.1f}s)")

        # Step 4 - Critic
        st.write("🧐 **Step 4/4** - Critic is reviewing the report...")
        t = time.time()
        state["feedback"] = to_text(critic_chain.invoke({"report": state["report"]}))
        timings["Critic"] = time.time() - t
        st.write(f"✅ Review complete ({timings['Critic']:.1f}s)")

        total = sum(timings.values())
        status.update(label=f"Research complete in {total:.1f}s", state="complete", expanded=False)

    state["topic"] = topic
    state["timings"] = timings
    state["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    return state


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "result" not in st.session_state:
    st.session_state.result = None
if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""
if "history" not in st.session_state:
    st.session_state.history = []


def set_example(text: str):
    st.session_state.topic_input = text


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🔬 Research System")
    st.caption("Multi-agent pipeline powered by LangChain, LangGraph & Gemini")

    st.markdown("### How it works")
    st.markdown(
        """
        1. **Search Agent** – finds recent sources  
        2. **Reader Agent** – scrapes the best URL  
        3. **Writer** – drafts the report  
        4. **Critic** – reviews and gives feedback
        """
    )

    st.markdown("### Try an example")
    examples = [
        "Latest advances in large language models",
        "Impact of AI on healthcare diagnostics",
        "Future of quantum computing",
    ]
    for ex in examples:
        st.button(ex, key=f"ex_{ex}", on_click=set_example, args=(ex,), use_container_width=True)

    if st.session_state.history:
        st.markdown("### Past topics (this session)")
        for i, h in enumerate(reversed(st.session_state.history)):
            st.caption(f"• {h['topic']}  \n  _{h['generated_at']}_")

    st.divider()
    if st.button("🗑️ Clear results", use_container_width=True):
        st.session_state.result = None
        st.rerun()


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("🔬 Multi-Agent AI Research System")
st.markdown("Enter a topic and let a team of AI agents research, write, and review a report for you.")

col_input, col_btn = st.columns([5, 1], vertical_alignment="bottom")
with col_input:
    topic = st.text_input(
        "Research topic",
        key="topic_input",
        placeholder="e.g. Latest advances in large language models",
    )
with col_btn:
    run_clicked = st.button("🚀 Run", type="primary", use_container_width=True)

if run_clicked:
    if not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        try:
            result = run_pipeline_with_ui(topic.strip())
            st.session_state.result = result
            st.session_state.history.append(
                {"topic": result["topic"], "generated_at": result["generated_at"]}
            )
        except Exception as e:
            st.error(f"Something went wrong while running the pipeline: {e}")
            with st.expander("Error details"):
                st.exception(e)

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
result = st.session_state.result
if result:
    st.divider()
    st.subheader(f"Results: {result['topic']}")
    st.caption(f"Generated on {result['generated_at']}")

    # Timing metrics
    metric_cols = st.columns(len(result["timings"]) + 1)
    for col, (name, secs) in zip(metric_cols, result["timings"].items()):
        col.metric(name, f"{secs:.1f}s")
    metric_cols[-1].metric("Total", f"{sum(result['timings'].values()):.1f}s")

    tab_report, tab_feedback, tab_search, tab_scraped = st.tabs(
        ["📄 Final Report", "🧐 Critic Feedback", "🔎 Search Results", "📖 Scraped Content"]
    )

    with tab_report:
        st.markdown(result["report"])
        st.download_button(
            "⬇️ Download report (.md)",
            data=result["report"],
            file_name=f"report_{result['topic'][:40].replace(' ', '_')}.md",
            mime="text/markdown",
        )

    with tab_feedback:
        st.markdown(result["feedback"])

    with tab_search:
        st.markdown(result["search_results"])

    with tab_scraped:
        st.markdown(result["scraped_content"])
else:
    st.info("Enter a topic above and click **Run** to start.")