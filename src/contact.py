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