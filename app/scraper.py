import logging
from pathlib import Path
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from app.config import BASE_SITE_URL, DATA_DIR, SOURCE_URL

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}


def get_doc_links() -> list[dict[str, str]]:
    """Parse the legislation page and extract all .doc file links."""
    response = httpx.get(SOURCE_URL, headers=HEADERS, timeout=30, follow_redirects=True)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    links = []

    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"]
        if href.lower().endswith((".doc", ".docx")):
            full_url = urljoin(BASE_SITE_URL, href)
            title = a_tag.get_text(strip=True) or Path(href).stem
            links.append({"url": full_url, "title": title, "filename": Path(href).name})

    # Deduplicate by filename
    seen = set()
    unique = []
    for link in links:
        if link["filename"] not in seen:
            seen.add(link["filename"])
            unique.append(link)

    logger.info("Found %d unique document links", len(unique))
    return unique


def download_docs(links: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
    """Download all .doc files to DATA_DIR. Returns list of downloaded file info."""
    if links is None:
        links = get_doc_links()

    downloaded = []

    with httpx.Client(timeout=60, headers=HEADERS, follow_redirects=True) as client:
        for link in links:
            filepath = DATA_DIR / link["filename"]

            if filepath.exists():
                logger.info("Already downloaded: %s", link["filename"])
                downloaded.append({**link, "path": str(filepath)})
                continue

            try:
                resp = client.get(link["url"])
                resp.raise_for_status()
                filepath.write_bytes(resp.content)
                logger.info("Downloaded: %s", link["filename"])
                downloaded.append({**link, "path": str(filepath)})
            except httpx.HTTPError as e:
                logger.error("Failed to download %s: %s", link["url"], e)

    logger.info("Downloaded %d/%d documents", len(downloaded), len(links))
    return downloaded
