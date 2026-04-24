import os
import pandas as pd
import folium
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from textblob import TextBlob
from gtts import gTTS
import speech_recognition as sr
from deep_translator import GoogleTranslator
from collections import Counter
import re
import json

# We will import _index from rag_pipeline to get documents
import rag_pipeline

# ── Map Generation ──────────────────────────────────────────────
def generate_map():
    locations = [
        {"name": "Jerusalem (Al-Quds)", "lat": 31.7683, "lon": 35.2137, "desc": "The capital of Palestine, central to its history, culture, and religious identity."},
        {"name": "Gaza", "lat": 31.5017, "lon": 34.4668, "desc": "One of the oldest cities in the world, a major port and cultural center."},
        {"name": "Ramallah", "lat": 31.9038, "lon": 35.2034, "desc": "A major Palestinian cultural and political center in the West Bank."},
        {"name": "Hebron (Al-Khalil)", "lat": 31.5326, "lon": 35.0998, "desc": "A historic city known for the Ibrahimi Mosque and traditional crafts."},
        {"name": "Nablus", "lat": 32.2211, "lon": 35.2544, "desc": "Famous for its traditional soap, knafeh, and historic old city."},
        {"name": "Haifa", "lat": 32.7940, "lon": 34.9896, "desc": "A historic coastal city with deep Palestinian heritage."},
        {"name": "Jaffa (Yafa)", "lat": 32.0504, "lon": 34.7522, "desc": "Historically one of Palestine's most important port cities, famous for its oranges."}
    ]
    
    m = folium.Map(location=[31.9, 35.2], zoom_start=8)
    for loc in locations:
        folium.Marker(
            [loc["lat"], loc["lon"]],
            popup=f"<b>{loc['name']}</b><br>{loc['desc']}",
            tooltip=loc["name"]
        ).add_to(m)
        
    map_path = "palestine_map.html"
    m.save(map_path)
    return map_path

# ── Timeline Generation ──────────────────────────────────────────────
def generate_timeline():
    timeline_html = """
    <div style="font-family: Arial, sans-serif; padding: 20px;">
        <h3>Historical Timeline of the Palestinian Cause</h3>
        <ul style="border-left: 2px solid #333; padding-left: 20px;">
            <li style="margin-bottom: 10px;"><b>1917:</b> Balfour Declaration issued by the British government.</li>
            <li style="margin-bottom: 10px;"><b>1947:</b> UN General Assembly adopts Resolution 181 (Partition Plan).</li>
            <li style="margin-bottom: 10px;"><b>1948:</b> The Nakba (Catastrophe); hundreds of thousands of Palestinians displaced.</li>
            <li style="margin-bottom: 10px;"><b>1967:</b> The Naksa (Setback); occupation of the West Bank, Gaza, and East Jerusalem.</li>
            <li style="margin-bottom: 10px;"><b>1987:</b> The First Intifada begins.</li>
            <li style="margin-bottom: 10px;"><b>1993:</b> Oslo Accords signed.</li>
            <li style="margin-bottom: 10px;"><b>2000:</b> The Second Intifada begins.</li>
            <li style="margin-bottom: 10px;"><b>Present:</b> Ongoing struggle for self-determination and human rights.</li>
        </ul>
    </div>
    """
    return timeline_html

# ── Word Cloud Generation ──────────────────────────────────────────────
def generate_wordcloud(doc_name="All"):
    if rag_pipeline._index is None:
        return None
    
    docstore = rag_pipeline._index.docstore
    nodes = list(docstore.docs.values())
    
    text = ""
    for node in nodes:
        if doc_name is None or doc_name == "All" or node.metadata.get("source") == doc_name:
            text += node.get_content() + " "
            
    if not text.strip():
        # Fallback if no text
        text = "Palestine History Culture Rights Peace Justice Freedom"
        
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    img_path = "wordcloud.png"
    plt.savefig(img_path, bbox_inches='tight')
    plt.close()
    return img_path

# ── Statistics Generation ──────────────────────────────────────────────
def get_statistics():
    if rag_pipeline._index is None:
        return pd.DataFrame(), pd.DataFrame()
        
    docstore = rag_pipeline._index.docstore
    nodes = list(docstore.docs.values())
    
    data = []
    for node in nodes:
        source = node.metadata.get("source", "Unknown")
        page = node.metadata.get("page_number", 0)
        length = len(node.get_content())
        data.append({"Source": source, "Page": page, "Length": length})
        
    df = pd.DataFrame(data)
    
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
        
    stats_df = df.groupby('Source').agg(
        Chunks=('Source', 'count'),
        Total_Length=('Length', 'sum'),
        Avg_Length=('Length', 'mean')
    ).reset_index()
    
    return stats_df, df

# ── Advanced Analytics ──────────────────────────────────────────────
def advanced_analytics(text):
    if not text or not text.strip():
        return "No text provided for analysis."
        
    blob = TextBlob(text)
    sentiment = blob.sentiment
    sentiment_str = f"Polarity: {sentiment.polarity:.2f} (Negative < 0 < Positive), Subjectivity: {sentiment.subjectivity:.2f} (Objective < 0.5 < Subjective)"
    
    words = re.findall(r'\b[A-Z][a-z]+\b', text)
    freq = Counter(words)
    common_entities = freq.most_common(10)
    
    analytics_report = f"### Sentiment Analysis\n{sentiment_str}\n\n"
    analytics_report += "### Frequent Capitalized Entities (Heuristic)\n"
    for ent, count in common_entities:
        analytics_report += f"- **{ent}**: {count}\n"
        
    return analytics_report

# ── Audio Features ──────────────────────────────────────────────
def text_to_speech(text, lang='en'):
    try:
        tts = gTTS(text=text, lang=lang)
        output_path = "output_audio.mp3"
        tts.save(output_path)
        return output_path
    except Exception as e:
        print(f"TTS Error: {e}")
        return None

def speech_to_text(audio_path):
    if not audio_path:
        return ""
    r = sr.Recognizer()
    try:
        with sr.AudioFile(audio_path) as source:
            audio_data = r.record(source)
            text = r.recognize_google(audio_data)
            return text
    except Exception as e:
        print(f"STT Error: {e}")
        return ""

# ── Translation ──────────────────────────────────────────────
def translate_text(text, target_lang='en'):
    try:
        translator = GoogleTranslator(source='auto', target=target_lang)
        return translator.translate(text)
    except Exception as e:
        print(f"Translation Error: {e}")
        return text

# ── Export Chat ──────────────────────────────────────────────
def export_chat_history(history):
    # history is a list of [user_message, bot_message]
    if not history:
        return None
    file_path = "chat_history.json"
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=4)
    return file_path
