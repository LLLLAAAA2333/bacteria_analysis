"""Check the assembled documents and make numbered PDF review sheets.

Reads existing scientific outputs; does not execute analyses or notebooks.
Run with the installed learn-visually Python environment.
"""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
import json
import re

import fitz
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports/all_results_20261106"
REVIEW = OUT / "visual_review"
STEMS = ["results_overview", "current_atlas", "historical_structure_atlas", "historical_local_atlas"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for key in ("src", "href"):
            if key in attrs:
                self.references.append(attrs[key])


def inspect():
    inventory = json.loads((OUT / "delivery_inventory.json").read_text())
    source_changes = []
    for name, expected in inventory["source_hashes"].items():
        path = ROOT / name
        if not path.is_file() or digest(path) != expected:
            source_changes.append(name)
    report = {"checked_at": datetime.now(timezone.utc).isoformat(),
              "source_files_checked": len(inventory["source_hashes"]),
              "changed_source_files": source_changes, "documents": {}}
    for stem in STEMS:
        manifest = json.loads((OUT / f"{stem}.build.json").read_text())
        parsed = References()
        parsed.feed((OUT / f"{stem}.html").read_text())
        missing = []
        for ref in parsed.references:
            url = urlsplit(ref)
            if url.scheme or not url.path:
                continue
            path = Path(unquote(url.path))
            path = path if path.is_absolute() else OUT / path
            if not path.exists():
                missing.append(ref)
        expected_ids = [f["id"] for f in inventory["figures"] if f["volume"] == stem]
        mismatch = [key for key, item in manifest["inputs"].items()
                    if item and digest(Path(item["path"])) != item["sha256"]]
        pdf = fitz.open(OUT / f"{stem}.pdf")
        pages = []
        for index, page in enumerate(pdf):
            box = page.rect
            outside = []
            for block in page.get_text("dict")["blocks"]:
                if "lines" not in block:
                    continue
                for line in block["lines"]:
                    for span in line["spans"]:
                        x0, y0, x1, y1 = span["bbox"]
                        if x0 < -1 or y0 < -1 or x1 > box.width + 1 or y1 > box.height + 1:
                            outside.append(span["text"])
            pages.append(dict(page=index + 1, width=box.width, height=box.height,
                              images=len(page.get_image_info()), outside_text=outside))
        (REVIEW / f"{stem}_page_audit.json").write_text(json.dumps(pages, ensure_ascii=False, indent=2))
        report["documents"][stem] = dict(
            pdf_sha256=digest(OUT / f"{stem}.pdf"), html_sha256=digest(OUT / f"{stem}.html"),
            page_count=len(pdf), figure_pages=sum(p["images"] for p in pages),
            text_outside_pages=[p["page"] for p in pages if p["outside_text"]],
            missing_local_references=missing, mismatched_author_inputs=mismatch,
            expected_figure_ids=len(expected_ids), missing_figure_ids=sorted(set(expected_ids) - parsed.ids),
            pdf_fonts=manifest["verification"]["pdf_fonts"],
            kami_verdict=manifest["kami"]["verdict"])
        pdf.close()
    report["volumes"] = dict(Counter(f["volume"] for f in inventory["figures"]))
    (REVIEW / "integrity_checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def contact_sheets():
    records = {}
    for stem in STEMS:
        images = sorted((OUT / f"{stem}-visual").glob("page-*.png"),
                        key=lambda path: int(re.search(r"page-(\d+)", path.name)[1]))
        page_count = len(fitz.open(OUT / f"{stem}.pdf"))
        images = images[:page_count]
        assert len(images) == page_count
        for old in REVIEW.glob(f"{stem}_contact_*.jpg"):
            old.unlink()
        for start in range(0, len(images), 9):
            sheet = Image.new("RGB", (2100, 2250), "#dedbd2")
            draw = ImageDraw.Draw(sheet)
            for offset, path in enumerate(images[start:start + 9]):
                x, y = (offset % 3) * 700, (offset // 3) * 750
                with Image.open(path) as source:
                    thumb = source.convert("RGB")
                    thumb.thumbnail((680, 705))
                    sheet.paste(thumb, (x + (700 - thumb.width) // 2, y + 30))
                draw.text((x + 12, y + 9), f"{stem}: page {start + offset + 1}", fill="#222222")
            sheet.save(REVIEW / f"{stem}_contact_{start // 9 + 1:02}.jpg", quality=88)
        records[stem] = dict(pdf_sha256=digest(OUT / f"{stem}.pdf"),
                             pages={p.name: digest(p) for p in images})
    (REVIEW / "contact_sheet_sources.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    REVIEW.mkdir(exist_ok=True)
    results = inspect()
    contact_sheets()
    print(json.dumps(results, ensure_ascii=False, indent=2))
