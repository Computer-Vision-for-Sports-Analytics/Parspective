"""The results page shown after a putt is analyzed: video and stats, then email.

``python -m parspective record`` calls :func:`serve_review`. It serves one capture on this
computer only, opens the browser, and returns when the user finishes.

Emails go through the mail server (``uvicorn app.main:app``) when it is running. Otherwise
they are sent from here, with the Gmail login in ``server/.env``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import smtplib
import socket
import webbrowser
from collections.abc import Callable
from pathlib import Path

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from parspective.result import AnalysisResult

from .share import EMAIL_RE, EmailNotConfiguredError, deliver_capture_email, smtp_credentials

log = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("review.html")
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"  # server/.env


def mail_server_url() -> str:
    """Same setting and default as emailShare/EmailShareService.py."""
    return os.getenv("PARSPECTIVE_API_URL", "http://127.0.0.1:8000").rstrip("/")


def mail_server_running() -> bool:
    try:
        return httpx.get(f"{mail_server_url()}/health", timeout=1).is_success
    except httpx.HTTPError:
        return False


class EmailRequest(BaseModel):
    email: str


def create_review_app(
    result: AnalysisResult, report: str, video: Path, on_finish: Callable[[], None]
) -> FastAPI:
    """The page and its routes, for one analyzed capture."""
    app = FastAPI(title="Parspective results", docs_url=None, redoc_url=None, openapi_url=None)
    video = video.resolve()

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(PAGE, media_type="text/html")

    @app.get("/video")
    def overlay_video() -> FileResponse:
        return FileResponse(video, media_type="video/mp4")

    @app.get("/data")
    def data() -> dict:
        return result.model_dump(mode="json")

    @app.get("/email")
    def email_status() -> dict:
        return {"ready": all(smtp_credentials()) or mail_server_running()}

    @app.post("/email")
    def email(request: EmailRequest) -> dict:
        address = request.email.strip()
        if not EMAIL_RE.match(address):
            raise HTTPException(400, "That doesn't look like an email address.")
        name = f"{Path(result.video.filename).stem}_overlay.mp4"

        if mail_server_running():
            try:
                with video.open("rb") as file:
                    httpx.post(
                        f"{mail_server_url()}/share",
                        data={
                            "email": address,
                            "stats": result.model_dump_json(),
                            "report": report,
                        },
                        files={"video": (name, file, "video/mp4")},
                        timeout=120,
                    ).raise_for_status()
            except httpx.HTTPError as error:
                log.error("Mail server request failed: %s", error)
                raise HTTPException(
                    502, "The mail server couldn't take the email. Check its window."
                ) from error
            # /share answers before Gmail does, so this can't promise it was delivered.
            return {"status": "queued", "recipient": address}

        try:
            deliver_capture_email(address, f"Here are your putting stats:\n\n{report}", name, video)
        except EmailNotConfiguredError as error:
            raise HTTPException(503, "Email isn't set up on this computer.") from error
        except smtplib.SMTPAuthenticationError as error:
            log.error("Gmail rejected the login: %s", error)
            raise HTTPException(
                502, "Gmail rejected the login. Check SMTP_USER and SMTP_PASSWORD in server/.env."
            ) from error
        except smtplib.SMTPRecipientsRefused as error:
            raise HTTPException(400, "Gmail refused that address. Check it and retry.") from error
        except (smtplib.SMTPException, OSError) as error:
            log.exception("Could not send the email")
            raise HTTPException(
                502, "Couldn't send the email. Check the internet connection and retry."
            ) from error
        return {"status": "sent", "recipient": address}

    @app.post("/finish")
    def finish() -> dict:
        on_finish()
        return {"status": "finished"}

    return app


def serve_review(result: AnalysisResult, report: str, video: Path) -> None:
    """Open the results page in the browser and wait until the user finishes (or Ctrl+C)."""
    load_dotenv(ENV_FILE)

    def stop() -> None:
        server.should_exit = True

    app = create_review_app(result, report, video, on_finish=stop)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))  # any free port, reachable from this computer only
        sock.listen()  # so the browser can connect before the server has finished starting
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        print(f"\nResults page: {url}")
        print("Click Finish on the page when you're done, or press Ctrl+C here.")
        webbrowser.open(url)
        with contextlib.suppress(KeyboardInterrupt):
            server.run(sockets=[sock])
