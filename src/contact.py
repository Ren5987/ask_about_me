import os
import logging

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

log = logging.getLogger("portfolio-rag")
router = APIRouter()


class ContactMessage(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    email: str = Field(max_length=120, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    message: str = Field(min_length=1, max_length=1000)


@router.post("/contact")
def send_contact(m: ContactMessage):
    url = os.getenv("FORMSPREE_URL", "")
    if not url:
        raise HTTPException(status_code=500, detail="Contact form is not set up")
    try:
        resp = httpx.post(url, json=m.model_dump(),
                          headers={"Accept": "application/json"}, timeout=10)
        resp.raise_for_status()
    except httpx.HTTPError:
        log.exception("Formspree failed")
        raise HTTPException(status_code=502, detail="Could not send the message")
    return {"ok": True}
# -----------------------------------------------------------------------Adding-----------------------------------------------------------

import re
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage


class Draft(BaseModel):
    name: str = ""
    email: str = ""
    message: str = ""


class ChatContact(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    draft: Draft = Draft()


class Extracted(BaseModel):
    name: str = Field(description="The visitor's own name, or empty")
    message: str = Field(description="What the visitor wants Rajesh to be told, or empty")


from prompts import CONTACT_PROMPT

def extract(text: str, draft: Draft) -> Extracted:
    first, backup = [
        ChatGroq(model=m, temperature=0, max_retries=0).with_structured_output(Extracted)
        for m in ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
    ]
    return first.with_fallbacks([backup]).invoke([
        SystemMessage(content=CONTACT_PROMPT),
        HumanMessage(content=f"Already known: {draft.model_dump()}\nNew text: {text}"),
    ])


@router.post("/contact-chat")
def contact_chat(c: ChatContact):
    d = c.draft.model_copy()
    found = re.search(r"[^@\s,;<>()]+@[^@\s,;<>()]+\.[A-Za-z]{2,}", c.text)
    if found:
        d.email = found.group()
    try:
        info = extract(c.text, d)
    except Exception:
        log.exception("Contact extraction failed")
        raise HTTPException(status_code=502, detail="Please try again")
    d.name = info.name.strip()[:80] or d.name
    d.message = info.message.strip()[:1000] or d.message

    fields = {"your name": d.name, "your email": d.email, "your message": d.message}
    missing = [label for label, value in fields.items() if not value]
    if missing:
        return {"sent": False, "draft": d.model_dump(),
                "answer": f"Please tell me {', '.join(missing)}. (Type cancel to stop.)"}

    send_contact(ContactMessage(**d.model_dump()))
    return {"sent": True,
            "answer": f"Message sent! Rajesh can reply to {d.email}.\n\nSent: {d.message}"}