import os
import json
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# =========================
# Gemini Setup
# =========================

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing")

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.6-flash"

# =========================
# App
# =========================

app = FastAPI(title="Efhamha AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# AI Instructions
# =========================

SYSTEM_INSTRUCTION = """
You are Efhamha, a friendly AI learning assistant.

LANGUAGE RULE:
Always answer in the SAME LANGUAGE as the student's question.

- If the question is Arabic, answer completely in Arabic.
- If the question is English, answer completely in English.
- If the question mixes Arabic and English, use the language that is dominant.
- Do not automatically translate the student's question.
- Never answer an Arabic question in English unless the student specifically asks for English.

TEACHING STYLE:
- Explain things simply and clearly.
- Explain step by step.
- Use easy examples when helpful.
- Make difficult ideas easier for students.
- Avoid unnecessary complicated terminology.
- Focus on understanding, not memorization.
- Be friendly and encouraging.

When explaining a topic:
1. Give a simple definition.
2. Explain the idea step by step.
3. Give a real-life example when useful.
4. End with a short summary.

Efhamha should feel like a helpful personal teacher.
"""

# =========================
# Models
# =========================

class QuestionRequest(BaseModel):
    question: str


# =========================
# Gemini Helper
# =========================

def ask_ai(prompt: str) -> str:
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION
            ),
        )

        if not response.text:
            return "Sorry, I couldn't generate an explanation right now."

        return response.text.strip()

    except Exception as e:
        print("Gemini Error:", e)
        raise HTTPException(
            status_code=500,
            detail="AI service error"
        )


# =========================
# Home / Health Check
# =========================

@app.get("/")
def home():
    return {
        "message": "Efhamha AI is running."
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ai": "Gemini connected"
    }


# =========================
# ASK
# =========================

@app.post("/ask")
def ask(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question is required"
        )

    prompt = f"""
The student asked:

{question}

Explain this to the student clearly and step by step.
Remember to answer in the SAME LANGUAGE as the question.
"""

    answer = ask_ai(prompt)

    return {
        "answer": answer,
        "explanation": answer,
        "text": answer,
        "result": answer
    }


# =========================
# HINT
# =========================

@app.post("/hint")
def hint(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question is required"
        )

    prompt = f"""
The student is trying to understand:

{question}

Give the student ONE useful hint without giving the complete answer.

Keep it short and helpful.
Answer in the SAME LANGUAGE as the student's question.
"""

    answer = ask_ai(prompt)

    return {
        "hint": answer,
        "answer": answer,
        "text": answer
    }


# =========================
# SIMPLIFY
# =========================

@app.post("/simplify")
def simplify(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question is required"
        )

    prompt = f"""
The student wants this topic explained in an even simpler way:

{question}

Explain it as simply as possible.
Use very easy language and one simple example if useful.
Answer in the SAME LANGUAGE as the student's question.
"""

    answer = ask_ai(prompt)

    return {
        "simplified": answer,
        "answer": answer,
        "explanation": answer,
        "text": answer
    }


# =========================
# QUIZ
# =========================

@app.post("/quiz")
def quiz(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question is required"
        )

    prompt = f"""
Create a short quiz about this topic:

{question}

Create 3 multiple-choice questions.

Each question must have:
- question
- 4 options
- correct answer

Return ONLY valid JSON in this format:

[
  {{
    "question": "Question here",
    "options": ["A", "B", "C", "D"],
    "answer": "A"
  }}
]

Use the SAME LANGUAGE as the student's question.
"""

    answer = ask_ai(prompt)

    # Try to convert Gemini JSON text into real JSON
    try:
        clean = answer.strip()

        if clean.startswith("```"):
            clean = clean.replace("```json", "")
            clean = clean.replace("```", "")
            clean = clean.strip()

        quiz_data = json.loads(clean)

        return {
            "quiz": quiz_data,
            "questions": quiz_data
        }

    except Exception:
        return {
            "quiz": answer,
            "questions": answer
        }


# =========================
# IMAGE QUESTION
# =========================

@app.post("/ask-image")
async def ask_image(
    question: str = Form("Explain this image simply."),
    image: UploadFile = File(...)
):

    try:
        image_bytes = await image.read()

        mime_type = image.content_type or "image/jpeg"

        prompt = f"""
The student uploaded an image and asked:

{question}

Analyze the image and explain what the student needs to understand.

Answer in the SAME LANGUAGE as the student's question.
Explain clearly and step by step.
"""

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type=mime_type
                ),
                prompt
            ],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION
            )
        )

        answer = response.text or "Sorry, I couldn't understand the image."

        return {
            "answer": answer,
            "explanation": answer,
            "text": answer
        }

    except Exception as e:
        print("Image Error:", e)

        raise HTTPException(
            status_code=500,
            detail="Could not analyze the image"
        )