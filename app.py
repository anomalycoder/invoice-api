import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

app = FastAPI(title="Invoice Extraction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class InvoiceRequest(BaseModel):
    invoice_text: str


@app.get("/")
def home():
    return {"status": "running"}


@app.post("/extract")
def extract(data: InvoiceRequest):

    prompt = f"""
You are an invoice information extraction system.

Extract the following fields.

Return ONLY valid JSON.

Required keys:

invoice_no
date
vendor
amount
tax
currency

Rules:

1. Always return ALL six keys.
2. Use null if unavailable.
3. date MUST be YYYY-MM-DD.
4. amount = subtotal BEFORE tax.
5. tax = tax amount only.
6. currency should be ISO currency code like INR, USD, EUR.
7. No markdown.
8. No explanation.

Invoice:

{data.invoice_text}
"""

    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        text = response.text.strip()

        if text.startswith("```"):
            text = text.replace("```json", "").replace("```", "").strip()

        result = json.loads(text)

        schema = {
            "invoice_no": None,
            "date": None,
            "vendor": None,
            "amount": None,
            "tax": None,
            "currency": None
        }

        for key in schema:
            if key in result:
                schema[key] = result[key]

        return schema

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
