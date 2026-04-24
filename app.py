import gradio as gr
import json
import os
from rag_pipeline import (
    initialise_pipeline,
    add_pdf_to_index,
    query_rag,
    summarise_document,
    compare_documents,
    analyse_discourse
)
from extensions import (
    generate_map,
    generate_timeline,
    generate_wordcloud,
    get_statistics,
    advanced_analytics,
    text_to_speech,
    speech_to_text,
    translate_text,
    export_chat_history
)

# Initialize the pipeline
initialise_pipeline()

MODELS = [
    "gpt-oss-120b",
    "google/gemma-4-31B",
    "openrouter/auto"
]

def get_document_list():
    """Read document filenames from disk — always fresh, supports Unicode/Arabic names."""
    docs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "documents")
    if not os.path.exists(docs_dir):
        return []
    return sorted(
        [f for f in os.listdir(docs_dir) if f.lower().endswith(".pdf")],
        key=lambda x: x.lower()
    )

def refresh_doc_dropdowns():
    """Return gr.update() calls for all document dropdowns."""
    docs = get_document_list()
    return (
        gr.update(choices=docs),
        gr.update(choices=docs),
        gr.update(choices=docs),
        gr.update(choices=["All"] + docs),
    )

def respond_advanced(message, audio_path, history, model_id):
    if audio_path and not message:
        message = speech_to_text(audio_path)
    
    if not message:
        return "", history
        
    answer, sources = query_rag(message, model_id=model_id)
    
    if sources:
        source_text = "\n\n**Sources:**\n"
        for i, s in enumerate(sources):
            source_text += f"- **{s['source']}** (Page {s['page']}, Score: {s['score']})\n"
        answer += source_text
        
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    return "", history

def clear_chat():
    return []

def toggle_translation(history):
    if not history:
        return history
    last_bot = history[-1]["content"]
    has_arabic = any("\u0600" <= c <= "\u06FF" for c in last_bot)
    target_lang = 'en' if has_arabic else 'ar'
    translated = translate_text(last_bot, target_lang=target_lang)
    history[-1]["content"] = translated
    return history

def get_audio_for_last_response(history):
    if not history:
        return None
    last_bot = history[-1]["content"]
    clean_text = last_bot.replace('*', '').replace('#', '').split("Sources:")[0]
    has_arabic = any("\u0600" <= c <= "\u06FF" for c in clean_text)
    lang = 'ar' if has_arabic else 'en'
    return text_to_speech(clean_text, lang=lang)

PALESTINE_CSS = """
/* ── Palestinian Theme ─────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&family=Inter:wght@400;500;600&display=swap');

:root {
    --pal-black:  #000000;
    --pal-white:  #FFFFFF;
    --pal-green:  #007A3D;
    --pal-red:    #CE1126;
    --pal-dark:   #0f1a10;
    --pal-card:   #111c12;
}

body, .gradio-container {
    background: linear-gradient(160deg, #0a0f0a 0%, #0d1a0d 50%, #0a120a 100%) !important;
    font-family: 'Inter', 'Cairo', sans-serif !important;
    color: #e8f5e8 !important;
}

/* Header flag bar */
.gradio-container > .main > header,
.gradio-container::before {
    content: '';
    display: block;
    height: 5px;
    background: linear-gradient(90deg, #000 33%, #fff 33%, #fff 66%, #007A3D 66%);
    border-bottom: 2px solid #CE1126;
}

/* Tabs */
.tab-nav button {
    background: transparent !important;
    color: #9dc99d !important;
    border-bottom: 2px solid transparent !important;
    font-weight: 500;
    transition: all 0.2s;
}
.tab-nav button.selected {
    color: #ffffff !important;
    border-bottom: 3px solid #007A3D !important;
    background: rgba(0,122,61,0.12) !important;
}
.tab-nav button:hover {
    color: #ffffff !important;
    background: rgba(0,122,61,0.08) !important;
}

/* Cards / Blocks */
.block, .gr-box, .form, div.svelte-1gfkn6j {
    background: #111c12 !important;
    border: 1px solid #1e3d1e !important;
    border-radius: 10px !important;
}

/* Primary buttons → green */
button.primary, .gr-button-primary {
    background: linear-gradient(135deg, #007A3D, #009e50) !important;
    border: none !important;
    color: white !important;
    font-weight: 600;
    border-radius: 8px !important;
    transition: opacity 0.2s;
}
button.primary:hover { opacity: 0.88; }

/* Secondary buttons */
button.secondary, .gr-button-secondary {
    background: transparent !important;
    border: 1px solid #007A3D !important;
    color: #7ecf7e !important;
    border-radius: 8px !important;
}

/* Inputs */
textarea, input[type=text], .gr-text-input {
    background: #0d1a0d !important;
    border: 1px solid #1e3d1e !important;
    color: #e8f5e8 !important;
    border-radius: 8px !important;
}

/* Chatbot bubbles */
.message.user { background: rgba(0,122,61,0.20) !important; border-radius:14px 14px 0 14px !important; }
.message.bot  { background: rgba(30,61,30,0.50) !important; border-radius:14px 14px 14px 0 !important; }

/* Dropdowns */
.gr-dropdown select, select {
    background: #0d1a0d !important;
    color: #e8f5e8 !important;
    border: 1px solid #1e3d1e !important;
}

/* Labels */
label span, .gr-form label {
    color: #9dc99d !important;
    font-weight: 600;
    font-size: 0.85rem;
    letter-spacing: 0.03em;
}

/* Dataframes */
.dataframe th { background: #007A3D !important; color: white !important; }
.dataframe tr:nth-child(even) { background: #0f1a10 !important; }
.dataframe tr:nth-child(odd)  { background: #111c12 !important; }

footer { visibility: hidden !important; }
"""

PROFILE_PIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profile_picture.png")

with gr.Blocks(title="Palestinian Agentic RAG Platform", css=PALESTINE_CSS) as demo:
    gr.Markdown(
        """
        <div style="display:flex;align-items:center;gap:16px;padding:12px 0;">
            <img src="/file=profile_picture.png" style="width:56px;height:56px;border-radius:50%;border:3px solid #007A3D;" />
            <div>
                <h1 style="margin:0;font-size:1.6rem;color:#ffffff;font-family:'Cairo',sans-serif;">🇵🇸 Palestinian Documents Agentic RAG</h1>
                <p style="margin:0;color:#9dc99d;font-size:0.9rem;">15 Official Documents · Agentic Retrieval · No Hallucination</p>
            </div>
        </div>
        """
    )
    
    with gr.Tabs():
        # 1. SMART CHAT
        with gr.TabItem("💬 Smart Chat"):
            model_chat = gr.Dropdown(choices=MODELS, value="gpt-oss-120b", label="Select Model")
            chatbot = gr.Chatbot(
                label="Agentic RAG Chatbot",
                height=520,
                avatar_images=(None, PROFILE_PIC),
                show_copy_button=True,
            )
            with gr.Row():
                with gr.Column(scale=8):
                    msg = gr.Textbox(label="Type your question here...", placeholder="What is the history of the Balfour Declaration?")
                with gr.Column(scale=1):
                    audio_in = gr.Audio(sources=["microphone"], type="filepath", label="Voice Input")
            
            with gr.Row():
                submit_btn = gr.Button("Submit", variant="primary")
                clear_btn = gr.Button("Clear Chat")
                
            with gr.Row():
                translate_btn = gr.Button("🔄 Auto-Translate Last Answer")
                speak_btn = gr.Button("🔊 Speak Last Answer")
                export_btn = gr.Button("💾 Export Chat")
                
            audio_out = gr.Audio(label="Voice Output", interactive=False)
            export_file = gr.File(label="Download Chat Export", interactive=False)
            
            submit_btn.click(respond_advanced, inputs=[msg, audio_in, chatbot, model_chat], outputs=[msg, chatbot])
            msg.submit(respond_advanced, inputs=[msg, audio_in, chatbot, model_chat], outputs=[msg, chatbot])
            clear_btn.click(clear_chat, outputs=chatbot)
            
            translate_btn.click(toggle_translation, inputs=chatbot, outputs=chatbot)
            speak_btn.click(get_audio_for_last_response, inputs=chatbot, outputs=audio_out)
            export_btn.click(export_chat_history, inputs=chatbot, outputs=export_file)
            
        # 2. DISCOURSE ANALYSIS
        with gr.TabItem("🔍 Discourse Analysis"):
            gr.Markdown("### Detect bias, framing, and text orientation")
            topic_input = gr.Textbox(label="Topic or Text to Analyze")
            model_discourse = gr.Dropdown(choices=MODELS, value="gpt-oss-120b", label="Select Model")
            analyse_btn = gr.Button("Analyze Discourse")
            analyse_output = gr.Textbox(label="Discourse Analysis Report", lines=15)
            analyse_btn.click(fn=analyse_discourse, inputs=[topic_input, model_discourse], outputs=analyse_output)

        # 3. COMPARE DOCUMENTS
        with gr.TabItem("⚖️ Compare Documents"):
            gr.Markdown("### Side-by-side comparison of two documents or topics")
            with gr.Row():
                doc1_input = gr.Dropdown(choices=get_document_list(), label="Document 1", allow_custom_value=True)
                doc2_input = gr.Dropdown(choices=get_document_list(), label="Document 2", allow_custom_value=True)
            aspect_input = gr.Textbox(label="Aspect to compare", value="Main themes and biases")
            model_compare_docs = gr.Dropdown(choices=MODELS, value="gpt-oss-120b", label="Select Model")
            compare_btn = gr.Button("Compare")
            compare_output = gr.Textbox(label="Comparison Result", lines=15)
            compare_btn.click(fn=compare_documents, inputs=[doc1_input, doc2_input, aspect_input, model_compare_docs], outputs=compare_output)

        # 4. DOCUMENT SUMMARY
        with gr.TabItem("📝 Document Summary"):
            gr.Markdown("### Auto-summarize any document")
            doc_name_input = gr.Dropdown(choices=get_document_list(), label="Select Document", allow_custom_value=True)
            model_summary = gr.Dropdown(choices=MODELS, value="gpt-oss-120b", label="Select Model")
            summarise_btn = gr.Button("Generate Summary")
            summarise_output = gr.Textbox(label="Summary", lines=10)
            summarise_btn.click(fn=summarise_document, inputs=[doc_name_input, model_summary], outputs=summarise_output)

        # 5. INTERACTIVE MAP
        with gr.TabItem("🗺️ Interactive Map"):
            gr.Markdown("### Palestinian historical locations and context")
            map_btn = gr.Button("Load Interactive Map")
            map_html = gr.HTML(label="Map View")
            
            def load_map_iframe():
                path = generate_map()
                with open(path, "r", encoding="utf-8") as f:
                    html_data = f.read()
                escaped_html = html_data.replace('"', '&quot;')
                return f'<iframe srcdoc="{escaped_html}" width="100%" height="600px" style="border:none;"></iframe>'
                    
            map_btn.click(load_map_iframe, outputs=map_html)

        # 6. HISTORICAL TIMELINE
        with gr.TabItem("⏳ Historical Timeline"):
            gr.Markdown("### Key Events Timeline")
            timeline_html = gr.HTML(value=generate_timeline())

        # 7. WORD CLOUD
        with gr.TabItem("☁️ Word Cloud"):
            gr.Markdown("### Word frequency visualization")
            wc_doc_name = gr.Dropdown(choices=["All"] + get_document_list(), value="All", label="Select Document (or 'All' for entire corpus)", allow_custom_value=True)
            wc_btn = gr.Button("Generate Word Cloud")
            wc_img = gr.Image(label="Word Cloud")
            wc_btn.click(fn=generate_wordcloud, inputs=wc_doc_name, outputs=wc_img)

        # 8. STATISTICS
        with gr.TabItem("📊 Statistics"):
            gr.Markdown("### Corpus metrics and distribution")
            stats_btn = gr.Button("Refresh Statistics")
            with gr.Row():
                stats_summary = gr.Dataframe(label="Document Summaries")
                stats_raw = gr.Dataframe(label="Raw Chunks")
            stats_btn.click(fn=get_statistics, outputs=[stats_summary, stats_raw])

        # 9. UPLOAD PDF
        with gr.TabItem("📄 Upload PDF"):
            gr.Markdown("### Add a new PDF to the index instantly")
            file_input = gr.File(label="Upload PDF", file_types=[".pdf"])
            with gr.Row():
                upload_btn = gr.Button("Add to Index", variant="primary")
                refresh_btn = gr.Button("🔄 Refresh Document Lists")
            upload_output = gr.Textbox(label="Status")

            def upload_and_refresh(file):
                status = add_pdf_to_index(file)
                d1, d2, ds, wc = refresh_doc_dropdowns()
                return status, d1, d2, ds, wc

            upload_btn.click(
                fn=upload_and_refresh,
                inputs=file_input,
                outputs=[upload_output, doc1_input, doc2_input, doc_name_input, wc_doc_name]
            )
            refresh_btn.click(
                fn=refresh_doc_dropdowns,
                outputs=[doc1_input, doc2_input, doc_name_input, wc_doc_name]
            )

        # 10. ADVANCED ANALYTICS
        with gr.TabItem("📈 Advanced Analytics"):
            gr.Markdown("### Sentiment trends and entity frequencies")
            analytics_input = gr.Textbox(label="Text to Analyze (Paste text or query)")
            analytics_btn = gr.Button("Run Analytics")
            analytics_output = gr.Markdown(label="Analytics Report")
            analytics_btn.click(fn=advanced_analytics, inputs=analytics_input, outputs=analytics_output)

        # 11. MULTI-MODEL COMPARISON
        with gr.TabItem("🤖 Multi-Model Comparison"):
            gr.Markdown("### Compare LLM Outputs (AI Grid vs OpenRouter)")
            mm_query = gr.Textbox(label="Query")
            with gr.Row():
                m1_dropdown = gr.Dropdown(choices=MODELS, value="gpt-oss-120b", label="Primary Model")
                m2_dropdown = gr.Dropdown(choices=MODELS, value="google/gemma-7b-it:free", label="Secondary Model")
            mm_btn = gr.Button("Compare")
            with gr.Row():
                mm_out1 = gr.Textbox(label="Primary Output", lines=10)
                mm_out2 = gr.Textbox(label="Secondary Output", lines=10)
                
            def compare_models(query, m1, m2):
                ans1, _ = query_rag(query, model_id=m1)
                ans2, _ = query_rag(query, model_id=m2)
                return ans1, ans2
                
            mm_btn.click(fn=compare_models, inputs=[mm_query, m1_dropdown, m2_dropdown], outputs=[mm_out1, mm_out2])

        # 12. ABOUT
        with gr.TabItem("ℹ️ About"):
            gr.Markdown(
                """
                ### About the Project
                This Agentic RAG Platform is exclusively built to answer questions regarding the Palestinian cause based entirely on 15 official, verified documents.
                
                **Methodology:**
                - Uses `LlamaIndex` for retrieval-augmented generation.
                - Strict system prompts to prevent hallucination and reliance on external knowledge.
                - Employs `intfloat/multilingual-e5-base` for dense multilingual embeddings.
                - Supports AI Grid and OpenRouter models.
                
                **Features:**
                - Multi-lingual Smart Chat with exact citations.
                - Map, Timeline, Word Cloud, and Statistical visualization.
                - Discourse & Sentiment Analysis.
                """
            )

if __name__ == "__main__":
    demo.launch(css="footer {visibility: hidden}")
