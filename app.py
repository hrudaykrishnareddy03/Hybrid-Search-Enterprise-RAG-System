import os
import traceback

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # silence Chroma telemetry

import gradio as gr
from config import FINAL_K
from ingestion.pipeline import ensure_index
from retrieval.hybrid import hybrid_search
from generation.chain import answer_question

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
ACCENT = "#1f6f5c"        # the one accent colour; change this to restyle the whole UI
ACCENT_DARK = "#195a4b"   # hover state
MAX_QUESTION_CHARS = 500
SNIPPET_CHARS = 600

EXAMPLES = [
    "What is a mutual fund?",
    "How does inflation affect my savings?",
    "What is a demat account?",
    "Difference between equity and debt investments",
    "What GST rate applies to cement?",
]

# ---------------------------------------------------------------
# Startup: build the index if missing, then warm up all models
# ---------------------------------------------------------------
print("Preparing index...")
ensure_index()
print("Warming up models...")
hybrid_search("warmup", final_k=1)
print("Ready.")


# ---------------------------------------------------------------
# Logic
# ---------------------------------------------------------------
def format_sources(sources):
    if not sources:
        return "No sources retrieved."

    blocks = []
    for s in sources:
        name = s["source"].split("/")[-1].replace("%20", " ")
        page = f", page {s['page']}" if s["page"] else ""
        score = f"  ·  relevance {s['rerank_score']:.2f}" if s["rerank_score"] is not None else ""
        snippet = s["snippet"].strip().replace("\n", " ")
        if len(snippet) > SNIPPET_CHARS:
            snippet = snippet[:SNIPPET_CHARS].rstrip() + "…"
        blocks.append(f"**[{s['id']}] {name}{page}**\n\n> {snippet}")
    return "\n\n".join(blocks)


def ask(question, mode, use_rerank, final_k):
    question = (question or "").strip()

    if not question:
        return "Please type a question first.", ""
    if len(question) > MAX_QUESTION_CHARS:
        return f"Please keep questions under {MAX_QUESTION_CHARS} characters.", ""

    try:
        result = answer_question(
            question, mode=mode, use_rerank=use_rerank, final_k=int(final_k)
        )
    except Exception:
        traceback.print_exc()  # full error goes to the Space logs, not to visitors
        return (
            "The language model is unavailable or rate-limited right now. "
            "Please try again in a moment.",
            "",
        )

    return result["answer"], format_sources(result["sources"])


def make_setter(text):
    def _set():
        return text
    return _set


# ---------------------------------------------------------------
# Look and feel
# ---------------------------------------------------------------
theme = gr.themes.Base(
    primary_hue="emerald",
    neutral_hue="gray",
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_sm,
).set(
    body_background_fill="#ffffff",
    background_fill_primary="#ffffff",
    background_fill_secondary="#ffffff",
    block_background_fill="#ffffff",
    block_border_width="1px",
    block_border_color="#e5e7eb",
    block_shadow="none",
    block_label_background_fill="#ffffff",
    block_label_text_color="#6b7280",
    block_title_text_color="#374151",
    input_background_fill="#ffffff",
    input_border_color="#d1d5db",
    input_border_color_focus=ACCENT,
    input_shadow="none",
    input_shadow_focus="0 0 0 3px rgba(31, 111, 92, 0.14)",
    button_primary_background_fill=ACCENT,
    button_primary_background_fill_hover=ACCENT_DARK,
    button_primary_border_color=ACCENT,
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_hover="#f9fafb",
    button_secondary_border_color="#d1d5db",
    button_secondary_text_color="#111827",
    checkbox_background_color_selected=ACCENT,
    checkbox_border_color_selected=ACCENT,
    slider_color=ACCENT,
)

CSS = """
:root { color-scheme: light; --accent: __ACCENT__; }
footer { display: none !important; }

.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
    padding-top: 28px !important;
}

/* Header */
.app-header { padding: 4px 0 22px 0; border-bottom: 1px solid #e5e7eb; margin-bottom: 22px; }
.app-eyebrow {
    font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: var(--accent); font-weight: 600; margin: 0 0 8px 0;
}
.app-title {
    font-size: 1.85rem; font-weight: 600; letter-spacing: -0.015em;
    color: #111827; margin: 0 0 10px 0; line-height: 1.2;
}
.app-sub { color: #4b5563; font-size: 0.97rem; line-height: 1.6; margin: 0 0 12px 0; max-width: 760px; }
.app-pipeline {
    font-family: "IBM Plex Mono", ui-monospace, monospace;
    font-size: 0.78rem; color: #6b7280; margin: 0;
}

/* Section labels */
.section-label {
    font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase;
    color: #6b7280; font-weight: 600; margin: 18px 0 8px 0;
}

/* Example questions */
.chip-row { gap: 8px !important; flex-wrap: wrap !important; }
.chip {
    font-size: 0.85rem !important; font-weight: 400 !important;
    min-width: 0 !important; width: auto !important; flex: 0 0 auto !important;
    border-radius: 4px !important; padding: 6px 12px !important;
}
.chip:hover { border-color: var(--accent) !important; color: var(--accent) !important; }

/* Answer panel */
#answer {
    border: 1px solid #e5e7eb !important;
    border-left: 3px solid var(--accent) !important;
    border-radius: 4px; padding: 16px 20px !important; min-height: 120px;
    font-size: 1rem; line-height: 1.7; color: #111827;
}
#answer p { margin: 0 0 0.7em 0; }
.placeholder { color: #9ca3af; }

/* Sources */
#sources { font-size: 0.9rem; line-height: 1.6; color: #374151; }
#sources p { margin: 0 0 0.4em 0; }
#sources blockquote {
    border-left: 2px solid #d1d5db; margin: 0 0 18px 0; padding: 2px 0 2px 12px;
    color: #4b5563; font-style: normal;
}
.chip, button.secondary {
    border: 1px solid #d1d5db !important;
    background: #ffffff !important;
}
"""
CSS = CSS.replace("__ACCENT__", ACCENT)

FORCE_LIGHT_JS = "() => { document.body.classList.remove('dark'); }"

HEADER_HTML = """
<div class="app-header">
  <p class="app-eyebrow">Retrieval-augmented generation</p>
  <h1 class="app-title">Hybrid Search Enterprise RAG</h1>
  <p class="app-sub">
    Ask questions about the indexed finance documents: the SEBI Financial Education Booklet
    and the CBIC GST Ready Reckoner. Every answer cites the passages it was built from.
  </p>
  <p class="app-pipeline">dense vectors + BM25 &rarr; reciprocal rank fusion &rarr; cross-encoder rerank &rarr; LLM</p>
</div>
"""

# ---------------------------------------------------------------
# Interface
# ---------------------------------------------------------------
with gr.Blocks(title="Hybrid Search Enterprise RAG", theme=theme, css=CSS, js=FORCE_LIGHT_JS) as demo:
    gr.HTML(HEADER_HTML)

    with gr.Row():
        with gr.Column(scale=3):
            question = gr.Textbox(
                label="Question",
                placeholder="Type your question here",
                lines=2,
                max_lines=4,
            )
            with gr.Row():
                submit = gr.Button("Ask", variant="primary")
                clear = gr.ClearButton(value="Clear")

            gr.HTML('<div class="section-label">Example questions</div>')
            with gr.Row(elem_classes="chip-row"):
                for example in EXAMPLES:
                    chip = gr.Button(example, size="sm", elem_classes="chip")
                    chip.click(make_setter(example), None, question)

            gr.HTML('<div class="section-label">Answer</div>')
            answer = gr.Markdown(
                '<span class="placeholder">Your answer will appear here.</span>',
                elem_id="answer",
            )

        with gr.Column(scale=2):
            with gr.Accordion("Retrieval settings", open=False):
                mode = gr.Dropdown(
                    choices=["hybrid", "dense", "sparse"],
                    value="hybrid",
                    label="Retrieval mode",
                    info="hybrid = dense + BM25 fused with RRF",
                )
                use_rerank = gr.Checkbox(value=True, label="Cross-encoder rerank")
                final_k = gr.Slider(1, 8, value=FINAL_K, step=1, label="Passages sent to the LLM")

            gr.HTML('<div class="section-label">Sources</div>')
            sources = gr.Markdown(
                '<span class="placeholder">Retrieved passages will appear here.</span>',
                elem_id="sources",
            )

    inputs = [question, mode, use_rerank, final_k]
    outputs = [answer, sources]

    submit.click(ask, inputs, outputs)
    question.submit(ask, inputs, outputs)
    clear.add([question, answer, sources])

if __name__ == "__main__":
    demo.queue(max_size=20, default_concurrency_limit=2).launch()