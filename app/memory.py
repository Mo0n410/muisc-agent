from __future__ import annotations

from app.db import Database
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.preference_repository import PreferenceRepository


def build_repositories(db: Database) -> tuple[ConversationRepository, PreferenceRepository]:
    return ConversationRepository(db), PreferenceRepository(db)
