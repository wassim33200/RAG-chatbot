import gradio as gr
from rag_pipeline import (
    initialise_pipeline,
    add_pdf_to_index,
    query_rag,
    summarise_document,
    compare_documents,
    analyse_discourse
)

# Initialize the pipeline when the app starts
initialise_pipeline()

def respond(message, history):
    # Gradio's ChatInterface passes message and history
    # query_rag returns (answer_text, list_of_source_dicts)
    answer, sources = query_rag(message)
    
    # Format the sources to be appended to the answer
    if sources:
        source_text = "\n\n**Sources:**\n"
        for i, s in enumerate(sources):
            source_text += f"- **{s['source']}** (Page {s['page']}, Score: {s['score']})\n"
        answer += source_text
    
    return answer

with gr.Blocks(title="Palestinian Documents RAG") as demo:
    gr.Markdown("# Palestinian Documents RAG System")
    gr.Markdown("Explore, query, and analyze the document repository.")
    
    with gr.Tabs():
        with gr.TabItem("💬 Q&A Chat"):
            chatbot = gr.ChatInterface(
                fn=respond,
                # remove additional attributes since gr.ChatInterface signature is simple
            )
            
        with gr.TabItem("📄 Upload PDF"):
            gr.Markdown("### Upload a new document to the index")
            file_input = gr.File(label="Upload PDF", file_types=[".pdf"])
            upload_btn = gr.Button("Add to Index")
            upload_output = gr.Textbox(label="Status", interactive=False)
            
            # Use add_pdf_to_index directly; Gradio File component provides the path
            upload_btn.click(fn=add_pdf_to_index, inputs=file_input, outputs=upload_output)
            
        with gr.TabItem("📝 Summarise Document"):
            gr.Markdown("### Summarise an existing document")
            doc_name_input = gr.Textbox(label="Document Name", placeholder="e.g. document_1.pdf")
            summarise_btn = gr.Button("Summarise")
            summarise_output = gr.Textbox(label="Summary", interactive=False, lines=10)
            
            summarise_btn.click(fn=summarise_document, inputs=doc_name_input, outputs=summarise_output)
            
        with gr.TabItem("⚖️ Compare Documents"):
            gr.Markdown("### Compare two documents")
            with gr.Row():
                doc1_input = gr.Textbox(label="Document 1 Name")
                doc2_input = gr.Textbox(label="Document 2 Name")
            aspect_input = gr.Textbox(label="Aspect to compare", value="main themes")
            compare_btn = gr.Button("Compare")
            compare_output = gr.Textbox(label="Comparison Result", interactive=False, lines=15)
            
            compare_btn.click(fn=compare_documents, inputs=[doc1_input, doc2_input, aspect_input], outputs=compare_output)
            
        with gr.TabItem("🔍 Discourse Analysis"):
            gr.Markdown("### Analyze the discourse and terminology around a topic")
            topic_input = gr.Textbox(label="Topic / Query")
            analyse_btn = gr.Button("Analyse")
            analyse_output = gr.Textbox(label="Analysis Result", interactive=False, lines=15)
            
            analyse_btn.click(fn=analyse_discourse, inputs=topic_input, outputs=analyse_output)

if __name__ == "__main__":
    demo.launch()
