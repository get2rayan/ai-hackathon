"""Speech-to-text transcription endpoints.

Audio recorded in the browser is uploaded here and forwarded to the
OpenAI transcription API; the plain-text transcript is returned so the
user can review it and send it as a chat message.
"""

import os

from flask import Blueprint, jsonify, request
from openai import OpenAI, OpenAIError

bp = Blueprint("speech", __name__)

# OpenAI transcription uploads are capped at 25 MB.
MAX_AUDIO_BYTES = 25 * 1024 * 1024

DEFAULT_SPEECH_TO_TEXT_MODEL = "whisper-1"

# File extensions accepted by the OpenAI transcription API.
SUPPORTED_AUDIO_EXTENSIONS = {
    "flac",
    "m4a",
    "mp3",
    "mp4",
    "mpeg",
    "mpga",
    "oga",
    "ogg",
    "wav",
    "webm",
}

# Map common audio content types to supported file extensions.
_AUDIO_EXTENSIONS_BY_TYPE = {
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/mp4": "mp4",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mpga": "mpga",
    "audio/oga": "oga",
    "audio/ogg": "ogg",
    "audio/opus": "ogg",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/webm": "webm",
    "video/mp4": "mp4",
    "video/webm": "webm",
}


def _audio_filename(filename, mimetype):
    """Pick a filename with an extension the transcription API accepts."""
    base = os.path.basename(filename or "").strip()
    if base and "." in base:
        extension = base.rsplit(".", 1)[-1].lower()
        if extension in SUPPORTED_AUDIO_EXTENSIONS:
            return base
    content_type = (mimetype or "").split(";")[0].strip().lower()
    extension = _AUDIO_EXTENSIONS_BY_TYPE.get(content_type, "webm")
    return f"recording.{extension}"


@bp.post("/api/transcribe")
def transcribe():
    """Transcribe an uploaded audio clip to text."""
    uploaded = request.files.get("audio")
    if uploaded is None:
        return jsonify(error="No audio file provided; expected field 'audio'."), 400

    audio_bytes = uploaded.read()
    if not audio_bytes:
        return jsonify(error="The uploaded audio file is empty."), 400
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return jsonify(error="The audio recording is too large."), 413

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return jsonify(error="Speech transcription is not configured on the server."), 503

    model = os.environ.get("SPEECH_TO_TEXT_MODEL", DEFAULT_SPEECH_TO_TEXT_MODEL)
    filename = _audio_filename(uploaded.filename, uploaded.mimetype)
    content_type = (uploaded.mimetype or "").split(";")[0].strip() or "application/octet-stream"

    kwargs = {}
    language = (request.form.get("language") or "").strip()
    if language:
        kwargs["language"] = language

    try:
        client = OpenAI(api_key=api_key)
        transcription = client.audio.transcriptions.create(
            file=(filename, audio_bytes, content_type),
            model=model,
            **kwargs,
        )
    except OpenAIError as exc:
        return jsonify(error=f"Transcription failed: {exc}"), 502

    text = getattr(transcription, "text", transcription)
    return jsonify(text=str(text).strip())
