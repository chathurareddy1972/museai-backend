from fastapi import FastAPI, Query, Response, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
import os
import requests
from dotenv import load_dotenv

# -------------------------------------------------
# INIT
# -------------------------------------------------
load_dotenv()
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HF_API_TOKEN = os.getenv("HF_API_TOKEN")

groq_client = Groq(api_key=GROQ_API_KEY)

HF_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"

# -------------------------------------------------
# HEALTH CHECK
# -------------------------------------------------
@app.get("/")
def home():
    return {"message": "MuseAI backend running"}

# -------------------------------------------------
# INTERNAL HELPER (Groq call)
# -------------------------------------------------
def groq_generate(prompt: str):
    completion = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return completion.choices[0].message.content

# -------------------------------------------------
# BRAND CHAT (UNCHANGED, SAFE)
# -------------------------------------------------
@app.get("/branding-chat")
def branding_chat(message: str):
    prompt = (
        "You are MuseAI, a creative branding assistant.\n"
        "Keep responses simple, friendly, and actionable.\n"
        "Use CAPITAL LETTERS for headings.\n"
        "Do NOT use markdown.\n\n"
        f"{message}"
    )
    return {"response": groq_generate(prompt)}

# -------------------------------------------------
# BRAND NAME GENERATOR
# -------------------------------------------------
@app.get("/generate/brand-name")
def generate_brand_name(idea: str):
    prompt = (
        "Generate 5 unique, creative brand names for this business idea.\n"
        "Avoid explanations.\n\n"
        f"Business idea: {idea}"
    )
    return {"response": groq_generate(prompt)}

# -------------------------------------------------
# BRAND DESCRIPTION GENERATOR
# -------------------------------------------------
@app.get("/generate/brand-description")
def generate_brand_description(description: str):
    prompt = (
        "Write a professional brand description (80-120 words).\n"
        "Clear, engaging, startup-friendly.\n\n"
        f"Business details: {description}"
    )
    return {"response": groq_generate(prompt)}

# -------------------------------------------------
# SOCIAL MEDIA CONTENT GENERATOR
# -------------------------------------------------
@app.get("/generate/social-content")
def generate_social_content(platform: str, content: str):
    prompt = (
        f"Create a {platform} post.\n"
        "Include caption, hashtags, and CTA.\n\n"
        f"Business content: {content}"
    )
    return {"response": groq_generate(prompt)}

# -------------------------------------------------
# SOCIAL MEDIA ANALYZER (SENTIMENT + INSIGHTS)
# -------------------------------------------------
@app.get("/analyze/social-media")
def analyze_social_media(text: str):
    prompt = (
        "Analyze the sentiment and engagement potential of this social media content.\n"
        "Provide sentiment, strengths, weaknesses, and improvement tips.\n\n"
        f"Content: {text}"
    )
    return {"response": groq_generate(prompt)}

# -------------------------------------------------
# MULTILINGUAL BRANDING
# -------------------------------------------------
@app.get("/translate/branding")
def translate_branding(text: str, language: str):
    prompt = (
        f"Translate the following branding content into {language}.\n"
        "Maintain brand tone and professionalism.\n\n"
        f"{text}"
    )
    return {"response": groq_generate(prompt)}

# -------------------------------------------------
# WATERMARK CHECKER (BASIC, REAL)
# -------------------------------------------------
@app.post("/check/watermark")
async def check_watermark(file: UploadFile = File(...)):
    filename = file.filename.lower()

    suspicious = any(word in filename for word in ["watermark", "sample", "preview"])

    return {
        "filename": filename,
        "watermark_detected": suspicious,
        "note": "This is a basic heuristic check. Advanced detection can be added later."
    }

# -------------------------------------------------
# LOGO GENERATOR (HUGGING FACE SDXL)
# -------------------------------------------------
@app.get("/generate-logo")
def generate_logo(
    brand_name: str = Query(...),
    style: str = Query("minimal")
):
    prompt = (
        f"A professional {style} logo design for a brand named {brand_name}. "
        "Clean, modern, flat vector style, white background."
    )

    headers = {
        "Authorization": f"Bearer {HF_API_TOKEN}"
    }

    response = requests.post(
        f"https://router.huggingface.co/hf-inference/models/{HF_MODEL}",
        headers=headers,
        json={"inputs": prompt}
    )

    if response.status_code != 200:
        return {
            "error": "Logo generation failed",
            "details": response.text
        }

    return Response(content=response.content, media_type="image/png")