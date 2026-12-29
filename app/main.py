"""Support Ticket Triage API.

    uvicorn app.main:app --port 8000

POST /v1/triage   (X-API-Key required) - route a ticket and produce a safe AI assist
GET  /health      liveness
GET  /ready       dependency status (ML source, FM provider, circuit-breaker state)
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import get_settings
from .fm_client import FAULTS
from .security import require_api_key
from .service import TriageService

log = logging.getLogger("triage.api")


class TicketIn(BaseModel):
    ticket_id: str = Field(default="T-ADHOC", max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    subject: str = Field(default="", max_length=300)
    body: str = Field(min_length=10, max_length=8000)
    channel: Literal["email", "web_form", "chat", "mobile_app"] = "email"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = TriageService(get_settings())
    yield


app = FastAPI(title="Support Ticket Triage API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):  # never leak stack traces or ticket content
    log.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"detail": "Internal error; the ticket was not processed."})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request):
    return request.app.state.service.health()


@app.post("/v1/triage", dependencies=[Depends(require_api_key)])
def triage(ticket: TicketIn, request: Request,
           x_fault_injection: str | None = Header(default=None, alias="X-Fault-Injection")):
    fault = None
    if x_fault_injection:
        if not get_settings().enable_fault_injection:
            raise HTTPException(400, "Fault injection is disabled in this environment")
        if x_fault_injection not in FAULTS:
            raise HTTPException(400, f"Unknown fault. Choose one of: {sorted(FAULTS)}")
        fault = x_fault_injection
    return request.app.state.service.triage(ticket.ticket_id, ticket.subject, ticket.body, ticket.channel, fault)
