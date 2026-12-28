import logging
import os

logger = logging.getLogger(__name__)


class HtmlCache:
    """Handles caching of fetched HTML to disk."""

    def __init__(self, cache_dir: str) -> None:
        self._cache_dir = cache_dir

    def _get_cache_path(self, url: str) -> str:
        safe_name = url.replace("/", "_").replace(":", "_")
        return os.path.join(self._cache_dir, f"{safe_name}.html")

    def get(self, url: str) -> str | None:
        cache_path = self._get_cache_path(url)
        if not os.path.exists(cache_path):
            return None
        logger.info("Loading cached HTML: %s", cache_path)
        with open(cache_path, encoding="utf-8") as f:
            return f.read()

    def save(self, url: str, content: str) -> None:
        cache_path = self._get_cache_path(url)
        os.makedirs(self._cache_dir, exist_ok=True)
        logger.info("Saving HTML to: %s", cache_path)
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(content)
