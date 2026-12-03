"""The results page. Gmail and the mail server are faked: no test sends a real email."""

import smtplib

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import review, share
from app.main import app as mail_app
from parspective.pipeline import analyze_pose
from parspective.pose import PoseSequence

VIDEO = b"fake overlay bytes"


class FakeGmail:
    sent: list = []
    login_error: Exception | None = None

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def login(self, user, password):
        if self.login_error:
            raise self.login_error

    def send_message(self, message):
        self.sent.append(message)


@pytest.fixture
def gmail(monkeypatch, tmp_path):
    monkeypatch.setattr(FakeGmail, "sent", [])
    monkeypatch.setattr(share.smtplib, "SMTP_SSL", FakeGmail)
    monkeypatch.setattr(share, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "secret")
    monkeypatch.setattr(review, "mail_server_running", lambda: False)
    return FakeGmail


@pytest.fixture
def overlay(tmp_path):
    path = tmp_path / "overlay.mp4"
    path.write_bytes(VIDEO)
    return path


@pytest.fixture
def finished():
    return []


@pytest.fixture
def client(overlay, finished):
    still = PoseSequence(
        timestamps_ms=np.arange(60) * 1000 / 60,
        landmarks=np.full((60, 33, 4), 0.5),
        fps=60,
        width=1280,
        height=720,
        model="test",
    )
    result = analyze_pose(still, "right", filename="my_putt.mp4")
    return TestClient(
        review.create_review_app(result, "THE REPORT", overlay, lambda: finished.append(True))
    )


def attachment(message):
    (part,) = message.iter_attachments()
    return part.get_filename(), part.get_content()


def test_page_video_and_data(client):
    assert "Your putt" in client.get("/").text
    assert client.get("/data").json()["video"]["filename"] == "my_putt.mp4"
    assert client.get("/video").content == VIDEO
    # Browsers ask for byte ranges to seek in the video.
    part = client.get("/video", headers={"Range": "bytes=0-3"})
    assert (part.status_code, part.content) == (206, VIDEO[:4])


def test_sends_directly_without_a_mail_server(client, gmail, overlay):
    response = client.post("/email", json={"email": " golfer@example.com "})
    assert response.json() == {"status": "sent", "recipient": "golfer@example.com"}
    (message,) = gmail.sent
    assert message["To"] == "golfer@example.com"
    assert "THE REPORT" in message.get_body().get_content()
    assert attachment(message) == ("my_putt_overlay.mp4", VIDEO)
    assert overlay.exists()  # /share deletes its uploaded copy; this is the only copy


def test_uses_the_mail_server_when_it_is_running(client, gmail, overlay, monkeypatch):
    mail_server = TestClient(mail_app)

    def post(url, *, timeout, **kwargs):
        assert url == "http://127.0.0.1:8000/share"
        return mail_server.post("/share", **kwargs)

    monkeypatch.delenv("PARSPECTIVE_API_URL", raising=False)
    monkeypatch.setattr(review, "mail_server_running", lambda: True)
    monkeypatch.setattr(review.httpx, "post", post)

    response = client.post("/email", json={"email": "golfer@example.com"})

    assert response.json() == {"status": "queued", "recipient": "golfer@example.com"}
    (message,) = gmail.sent
    assert "THE REPORT" in message.get_body().get_content()
    assert attachment(message) == ("my_putt_overlay.mp4", VIDEO)
    assert overlay.exists()


def test_mail_server_failure_is_reported(client, gmail, monkeypatch):
    def post(*args, **kwargs):
        raise httpx.ConnectError("gone")

    monkeypatch.setattr(review, "mail_server_running", lambda: True)
    monkeypatch.setattr(review.httpx, "post", post)
    response = client.post("/email", json={"email": "golfer@example.com"})
    assert response.status_code == 502
    assert "mail server" in response.json()["detail"]


def test_bad_address_is_rejected(client, gmail):
    assert client.post("/email", json={"email": "nope"}).status_code == 400
    assert gmail.sent == []


def test_email_not_set_up(client, gmail, monkeypatch):
    assert client.get("/email").json() == {"ready": True}
    monkeypatch.delenv("SMTP_PASSWORD")
    assert client.get("/email").json() == {"ready": False}
    assert client.post("/email", json={"email": "golfer@example.com"}).status_code == 503


def test_gmail_login_failure_is_reported(client, gmail, monkeypatch):
    monkeypatch.setattr(gmail, "login_error", smtplib.SMTPAuthenticationError(535, b"no"))
    response = client.post("/email", json={"email": "golfer@example.com"})
    assert response.status_code == 502
    assert "Gmail rejected the login" in response.json()["detail"]


def test_finish(client, finished):
    assert client.post("/finish").status_code == 200
    assert finished == [True]
