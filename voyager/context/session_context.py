from datetime import datetime, timedelta, timezone
from typing import Optional, Dict
import uuid
from voyager.state.analysis_models import ImageAnalysisResult
from utils.logger import get_logger

logger = get_logger(__name__)


class SessionContext:
    """Lightweight in-memory session cache for image analysis results."""

    def __init__(self):
        # Each key: session_id, value: dict with 'image_analysis' and timestamps
        self.sessions: Dict[str, dict] = {}

    def get(self, session_id: str) -> Optional[dict]:
        """Retrieve session data if it exists."""
        session = self.sessions.get(session_id)
        if session:
            session["last_accessed"] = datetime.now(timezone.utc)
        return session

    def upsert(self, session_id: str, image_analysis: ImageAnalysisResult):
        """Update (or create) a session with new image analysis results."""
        if session_id not in self.sessions:
            logger.info(f"No existing session found for {session_id}. Creating one.")
            self.sessions[session_id] = {
                "image_analysis": image_analysis,
                "created_at": datetime.now(timezone.utc),
                "last_accessed": datetime.now(timezone.utc),
            }
        else:
            self.sessions[session_id]["image_analysis"] = image_analysis
            self.sessions[session_id]["last_accessed"] = datetime.now(timezone.utc)
        logger.info(f"Session {session_id} updated with new image analysis.")

    def cleanup(self, expiry_hours: int = 24):
        """Remove stale sessions older than given hours."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=expiry_hours)
        expired = [
            sid for sid, sess in self.sessions.items()
            if sess["last_accessed"] < cutoff
        ]
        for sid in expired:
            del self.sessions[sid]
            logger.info(f"Expired session removed: {sid}")


# Global instance
session_context = SessionContext()
