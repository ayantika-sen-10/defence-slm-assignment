import re

from collect_sources import compact
from validate_dataset import unsafe_terms


ADDITIONAL_UNSAFE = re.compile(
    r"\b(?:artillery|guns?|rifles?|rockets?|fighter|helicopters?|aircraft|airfields?"
    r"|armou?red|tanks?|rpas?|high[\s-]+altitude|prachand|hijack(?:ing|ed)?"
    r"|terroris[mt]|battlefield|strikes?"
    r"|pulwama|sindoor)\b",
    re.IGNORECASE,
)


def normalize_pdf_text(text):
    return compact(re.sub(r"[\uf076\uf0b7\u2756]", " • ", text))


def static_unsafe_terms(text):
    return sorted(set(unsafe_terms(text)) | {match.group(0).lower() for match in ADDITIONAL_UNSAFE.finditer(text)})


def format_pages(pages):
    if (
        not isinstance(pages, list)
        or len(pages) != 2
        or not all(isinstance(page, int) and not isinstance(page, bool) for page in pages)
        or pages[0] < 1
        or pages[0] > pages[1]
    ):
        raise ValueError(f"Invalid source page range: {pages!r}")
    return str(pages[0]) if pages[0] == pages[1] else f"{pages[0]}-{pages[1]}"
