"""Stable source identity for plain videos and legacy episode-labelled inputs."""
import re


def source_id(source, *, video_sha256=None):
    """Resolve without rewriting evidence; known episode IDs remain unchanged.

    A content-derived ID identifies identical video bytes, not a guessed dataset
    episode or task class. Callers with a known episode can keep that broader ID.
    Posture retrieval must still exclude the video SHA independently of this ID.
    """
    digest = source.get('video_sha256', video_sha256)
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('Source video SHA256 required to resolve source_id')
    if video_sha256 is not None and digest != video_sha256:
        raise ValueError('Source video SHA256 mismatch while resolving source_id')
    if 'source_id' in source:
        identity = source['source_id']
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError('source_id must be a nonempty string when provided')
        return identity
    return 'video_sha256:' + digest
