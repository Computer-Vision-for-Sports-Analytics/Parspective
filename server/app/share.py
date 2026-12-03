# this uses Gmail smtp instead of a verified domain


# import base64 #this is used in resend
import json
import logging
import mimetypes
import os
import re
import shutil
import smtplib
import subprocess
import tempfile
from email.message import EmailMessage
from pathlib import Path
from typing import Annotated
from uuid import uuid4

# import resend not needed if using gmail smtp
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

log = logging.getLogger(__name__)

# resend.api_key = os.getenv("RESEND_API_KEY", "") #only for resend
# FROM_EMAIL = os.getenv("RESEND_FROM", "onboarding@resend.dev")
# MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024  # keep below Resend's 40MB payload limit after base64

EMAIL_RE = re.compile(
    r"^[^\s@]+@[^\s@]+\.[^\s@]{2,}$"
)  # email format check (an @ somthing a dot and at least 2 char) does not prove the email exists
UPLOAD_DIR = Path(os.getenv("PARSPECTIVE_UPLOAD_DIR", "/tmp/parspective_uploads"))

# credentials are not hardcoded: see smtp_credentials()
# SMTP_USER is parspective.app@gmail.com, SMTP_PASSWORD is the app password
MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024  # Gmail's 25 MB limit applies after base64 (~33% overhead)

router = APIRouter()  # creates a group of routes that the main app includes

# !! this is if using Resend.com which needs a domain
# def send_capture_email(
#    to_email: str,
#    stats: dict,
#    display_filename: str,
#    saved_video_path: Path,
# ) -> None:
#    if not resend.api_key:
#        log.error("RESEND_API_KEY is not set; skipping email to %s", to_email)
#        return
#
#    attachments = []
#    if saved_video_path.exists() and saved_video_path.stat().st_size <= MAX_ATTACHMENT_BYTES:
#        encoded_video = base64.b64encode(saved_video_path.read_bytes()).decode("ascii")
#        attachments.append({"filename": display_filename, "content": encoded_video})
#    elif saved_video_path.exists():
#        log.warning("Video too large for email attachment (%s); sending stats only", display_filename)
#
#    params: resend.Emails.SendParams = {
#        "from": FROM_EMAIL,
#        "to": [to_email],
#        "subject": f"Your Parspective Capture — {display_filename}",
#        "html": (
#            f"<p>Here are your capture stats for <strong>{display_filename}</strong>:</p>"
#            f"<pre>{json.dumps(stats, indent=2)}</pre>"
#        ),
#        "attachments": attachments,
#    }
#
#    try:
#        resend.Emails.send(params)
#        log.info("Sent capture email to %s", to_email)
#    except Exception:
#        log.exception("Failed to send capture email to %s", to_email)


# finds an ffmpeg binary. First tries imageio_ffmpeg
# A pip package that bundles ffmpeg,  if not installed goes back to ffmpeg
def _ffmpeg_path() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg")


# Reencodes a video too large and compresses it to make sure the video is sent even if too big
def shrink_video(src: Path, max_bytes: int) -> Path | None:
    """Re-encode to 720p H.264. Returns the new file, or None if it fails or is still too big."""
    ffmpeg = _ffmpeg_path()
    if not ffmpeg:
        log.error("ffmpeg not available; skipping compression")
        return None

    out = Path(tempfile.gettempdir()) / f"small_{uuid4().hex}.mp4"
    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(src),
                "-vcodec",
                "libx264",
                "-crf",
                "28",
                "-preset",
                "veryfast",
                "-vf",
                "scale=-2:720",
                "-an",
                str(out),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
    except (subprocess.SubprocessError, FileNotFoundError):
        log.exception("ffmpeg compression failed")
        out.unlink(missing_ok=True)
        return None

    if out.stat().st_size <= max_bytes:
        return out
    out.unlink(missing_ok=True)
    return None


class EmailNotConfiguredError(RuntimeError):
    """SMTP_USER / SMTP_PASSWORD are not set."""


def smtp_credentials() -> tuple[str, str]:
    """Gmail address and app password. Read on each call so a .env file can be loaded first."""
    return os.getenv("SMTP_USER", ""), os.getenv("SMTP_PASSWORD", "")


# builds the email and sends it. Raises if it can't be sent, and never deletes video_path
def deliver_capture_email(
    to_email: str, body: str, display_filename: str, video_path: Path
) -> None:
    user, password = smtp_credentials()
    if not user or not password:  # crediental checking
        raise EmailNotConfiguredError("SMTP_USER and SMTP_PASSWORD are not set")

    temp_path = None
    try:
        # Decide what (if anything) to attach
        attach_path = None
        has_video = video_path.exists()
        if has_video:
            if video_path.stat().st_size <= MAX_ATTACHMENT_BYTES:
                attach_path = video_path
            else:
                temp_path = shrink_video(video_path, MAX_ATTACHMENT_BYTES)
                attach_path = temp_path
        # if a video existed vbut couldnt be attached a msg lets the recipiant know
        if has_video and attach_path is None:
            body += "\n\n(Your video was too large to attach to this email.)"
        # attaches video
        msg = EmailMessage()
        msg["From"] = f"Parspective <{user}>"
        msg["To"] = to_email
        msg["Subject"] = f"Your Parspective Capture — {display_filename}"
        msg.set_content(body)

        if attach_path:
            # a compressed file is always .mp4, so name it accordingly
            attach_name = (
                display_filename
                if attach_path == video_path
                else f"{Path(display_filename).stem}.mp4"
            )
            ctype = mimetypes.guess_type(attach_name)[0] or "video/mp4"
            maintype, subtype = ctype.split("/", 1)
            msg.add_attachment(
                attach_path.read_bytes(),
                maintype=maintype,
                subtype=subtype,
                filename=attach_name,
            )

        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=120) as smtp:
            smtp.login(user, password)
            smtp.send_message(msg)
        log.info("Sent capture email to %s", to_email)
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)


# this is the core func that runs in the background after the HTTp response has gone out
def send_capture_email(
    to_email, stats, display_filename, saved_video_path: Path, report: str | None = None
):
    try:
        # build the body: the readable report if there is one, else the stats as printed JSON.
        body = f"Here are your capture stats:\n\n{report or json.dumps(stats, indent=2)}"
        deliver_capture_email(to_email, body, display_filename, saved_video_path)
    except EmailNotConfiguredError:
        log.error("SMTP credentials not set; skipping email to %s", to_email)
    except Exception:
        log.exception("Failed to send capture email to %s", to_email)
    finally:
        saved_video_path.unlink(missing_ok=True)


# this is the HTTP endpoint
@router.post("/share")
async def share(
    background_tasks: BackgroundTasks,
    email: Annotated[str, Form()],
    stats: Annotated[str, Form()],
    video: Annotated[UploadFile, File()],
    report: Annotated[str | None, Form()] = None,
) -> dict:
    cleaned_email = email.strip()
    if not EMAIL_RE.match(cleaned_email):
        raise HTTPException(status_code=400, detail="Invalid email address")

    try:
        parsed_stats = json.loads(stats)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid stats JSON") from exc

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    display_filename = Path(video.filename or "capture.mp4").name
    disk_filename = f"{uuid4().hex}_{display_filename}"
    saved_path = UPLOAD_DIR / disk_filename

    # Stream in chunks so large video uploads stay memory-safe
    with saved_path.open("wb") as out_file:
        while chunk := await video.read(1024 * 1024):
            out_file.write(chunk)

    await video.close()

    background_tasks.add_task(
        send_capture_email,
        cleaned_email,
        parsed_stats,
        display_filename,
        saved_path,
        report,
    )

    return {
        "status": "queued",
        "recipient": cleaned_email,
        "filename": display_filename,
    }
