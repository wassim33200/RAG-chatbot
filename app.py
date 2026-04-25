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
    last_msg = history[-1]
    last_bot_raw = last_msg["content"] if isinstance(last_msg, dict) else getattr(last_msg, "content", "")
    
    # In Gradio 5.x, content can sometimes be a tuple or list for multimodal messages.
    if isinstance(last_bot_raw, (list, tuple)):
        last_bot = last_bot_raw[0] if len(last_bot_raw) > 0 else ""
        if isinstance(last_bot, dict) and "text" in last_bot:
            last_bot = last_bot["text"]
        elif hasattr(last_bot, "text"):
            last_bot = last_bot.text
    else:
        last_bot = str(last_bot_raw)
        
    # Separate the answer from the sources to avoid translating metadata and hitting 5000 char limits
    parts = last_bot.split("\n\n**Sources:**\n")
    main_text = parts[0]
    sources_text = "\n\n**Sources:**\n" + parts[1] if len(parts) > 1 else ""
    
    has_arabic = any("\u0600" <= c <= "\u06FF" for c in main_text)
    target_lang = 'en' if has_arabic else 'ar'
    
    # Translate only the main text
    translated_main = translate_text(main_text, target_lang=target_lang)
    translated_full = translated_main + sources_text
    
    if isinstance(last_msg, dict):
        history[-1]["content"] = translated_full
    else:
        history[-1].content = translated_full
        
    return list(history)

def get_audio_for_last_response(history):
    if not history:
        return None
    last_msg = history[-1]
    last_bot_raw = last_msg["content"] if isinstance(last_msg, dict) else getattr(last_msg, "content", "")
    
    if isinstance(last_bot_raw, (list, tuple)):
        last_bot = last_bot_raw[0] if len(last_bot_raw) > 0 else ""
        if isinstance(last_bot, dict) and "text" in last_bot:
            last_bot = last_bot["text"]
        elif hasattr(last_bot, "text"):
            last_bot = last_bot.text
    else:
        last_bot = str(last_bot_raw)
        
    # Safely strip out sources block
    main_text = last_bot.split("\n\n**Sources:**\n")[0]
    clean_text = main_text.replace('*', '').replace('#', '')
    
    has_arabic = any("\u0600" <= c <= "\u06FF" for c in clean_text)
    lang = 'ar' if has_arabic else 'en'
    return text_to_speech(clean_text, lang=lang)

PALESTINE_CSS = """
/* Palestinian Theme */
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&family=Inter:wght@400;500;600&display=swap');

/* Keffiyeh/Checker Background */
body, .gradio-container, .main, .wrap {
    background-color: #0B120E !important;
    background-image: url("data:image/svg+xml,%3Csvg width='40' height='40' viewBox='0 0 40 40' xmlns='http://www.w3.org/2000/svg'%3E%3Cpath d='M0 20 L20 0 L40 20 L20 40 Z' fill='none' stroke='%23ffffff' stroke-opacity='0.07' stroke-width='1'/%3E%3C/svg%3E") !important;
    background-repeat: repeat !important;
    background-attachment: fixed !important;
    font-family: 'Inter', 'Cairo', sans-serif !important;
    color: #e8f5e8 !important;
}

/* Palestinian Flag Top Border */
.gradio-container {
    border-top: 12px solid !important;
    border-image: linear-gradient(to right, #000000 33%, #FFFFFF 33%, #FFFFFF 66%, #007A3D 66%) 1 !important;
}

/* Chatbot Container */
#pali-chatbot {
    background: rgba(18, 28, 22, 0.7) !important;
    border: 2px solid #007A3D !important;
}

/* Tabs */
.tab-nav button {
    background: #0B120E !important;
    color: #9dc99d !important;
    border-bottom: 2px solid transparent !important;
    font-weight: 500;
    transition: all 0.2s ease;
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
.tab-nav {
    border-bottom: 2px solid #CE1126 !important;
}

/* Primary Buttons */
button.primary, .gr-button-primary, button[variant="primary"] {
    background: linear-gradient(135deg, #007A3D, #009e50) !important;
    border: none !important;
    color: white !important;
    font-weight: 600;
    transition: opacity 0.2s;
}
button.primary:hover, button[variant="primary"]:hover { opacity: 0.88; }

/* Secondary Buttons */
button.secondary, .gr-button-secondary, button[variant="secondary"] {
    background: #0a0f0a !important;
    border: 1px solid #007A3D !important;
    color: #7ecf7e !important;
}

/* Inputs, Textareas, and Dropdowns */
textarea, input[type=text], input[type=search], select, div.wrap-inner, div[role="listbox"], div[role="combobox"] {
    background-color: #000000 !important;
    border: 1px solid #A49966 !important;
    color: #ffffff !important;
    caret-color: #007A3D;
}
textarea:focus, input[type=text]:focus, input[type=search]:focus {
    border-color: #007A3D !important;
    outline: none !important;
    box-shadow: 0 0 0 2px rgba(0,122,61,0.25) !important;
}

/* Chatbot Message Bubbles */
.message.user { background: rgba(0,122,61,0.20) !important; }
.message.bot  { background: rgba(30,61,30,0.50) !important; }

/* Labels */
label span, .gr-form label, label > span {
    color: #9dc99d !important;
    font-weight: 600;
    font-size: 0.85rem;
    letter-spacing: 0.03em;
}

/* Dataframes */
.dataframe th { background: #007A3D !important; color: white !important; }
.dataframe tr:nth-child(even) { background: #0f1a10 !important; }
.dataframe tr:nth-child(odd)  { background: #111c12 !important; }

/* Scrollbars */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0B120E; }
::-webkit-scrollbar-thumb { background: #007A3D; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #009e50; }

/* Title glow */
h1 { text-shadow: 0 0 20px rgba(0,122,61,0.4); }

footer { visibility: hidden !important; }
"""

PROFILE_PIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profile_picture.png")

with gr.Blocks(title="Palestinian Agentic RAG Platform") as demo:
    gr.Markdown(
        """
        <div style="display:flex;align-items:center;gap:16px;padding:12px 0;">
            <img src="/file=profile_picture.png" style="width:70px;height:70px;border-radius:50%;border:3px solid #007A3D;" />
            <div>
                <h1 style="margin:0;font-size:1.6rem;color:#ffffff;font-family:'Cairo',sans-serif;"> AI for a Free Palestine </h1>
                <p style="margin:0;color:#9dc99d;font-size:0.9rem;">   Ask . Learn . Understand — in support of a free Palestine.</p>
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
                elem_id="pali-chatbot",
            )
            with gr.Row():
                with gr.Column(scale=8):
                    msg = gr.Textbox(label="Type your question here...", placeholder="What is the history of the Balfour Declaration?")
                with gr.Column(scale=1):
                    audio_in = gr.Audio(sources=["microphone"], type="filepath", label="Voice Input", format="wav")
            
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
                m2_dropdown = gr.Dropdown(choices=MODELS, value="google/gemma-4-31B", label="Secondary Model")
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
    demo.launch(css=PALESTINE_CSS)
