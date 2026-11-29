import os

from dotenv import load_dotenv
from flask import Flask, jsonify
from tdapp import pages, speech

def create_app():
    load_dotenv()
    app=Flask(__name__)
    app.config['SECRET_KEY']='433556ae5648dc045b0854f509031ad6568790cf11130e85'
    # Keep the UI service independent while letting templates target the API service.
    app.config["LANGSERVE_URL"] = os.environ.get(
        "LANGSERVE_URL",
        "http://127.0.0.1:8000",
    ).rstrip("/")
    # Cap uploads (audio transcription clips are the largest uploads; OpenAI allows 25 MB).
    # Leave slack for multipart framing; the precise size check lives in the transcribe view.
    app.config["MAX_CONTENT_LENGTH"] = speech.MAX_AUDIO_BYTES + 1024 * 1024

    app.register_blueprint(pages.bp)
    app.register_blueprint(speech.bp)

    @app.errorhandler(413)
    def request_too_large(error):
        return jsonify(error="The uploaded file is too large."), 413

    @app.context_processor
    def inject_langserve_url():
        return {"langserve_url": app.config["LANGSERVE_URL"]}

    return app
