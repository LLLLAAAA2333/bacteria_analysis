"""Check the shipped Kami handbook; visual inspection is recorded separately."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import fitz
from check_delivery import InspectHTML

OUT = Path(__file__).resolve().parent


def check():
    markup = (OUT / 'linux_manual.html').read_text()
    parser = InspectHTML()
    parser.feed(markup)
    forbidden = ['a', 'area', 'nav', 'button', 'input', 'select', 'form',
                 'iframe', 'script', 'details', 'base']
    assert not any(parser.tags[tag] for tag in forbidden)
    assert not parser.links and not parser.events and not parser.targets
    assert len(parser.images) == 1
    assert all(image.startswith('data:image/png;base64,') for image in parser.images)
    assert not re.search(r'url\([\s\"\x27]*https?://', markup)
    document = fitz.open(OUT / 'linux_manual.pdf')
    assert not document.get_toc() and not any(page.get_links() for page in document)
    actions = []
    for xref in range(1, document.xref_length()):
        obj = document.xref_object(xref)
        if re.search(r'/S\s*/(URI|GoToR?|Launch|JavaScript)\b|/OpenAction\b', obj):
            actions.append(xref)
    assert not actions
    font_counts = Counter()
    pages = []
    text = ''
    for i, page in enumerate(document):
        page_text = page.get_text()
        text += page_text
        assert len(page_text.strip()) > 20
        pages.append(dict(page=i + 1, characters=len(page_text), images=len(page.get_images())))
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    count = sum('\u4e00' <= char <= '\u9fff' for char in span['text'])
                    if count:
                        font_counts[span['font']] += count
    assert font_counts and all('TsangerJinKai' in name for name in font_counts)
    evidence = json.loads((OUT / 'checkpoint_verification.json').read_text())
    assert evidence['status'] == 'PASS' and evidence['completed_folds'] == list(range(12))
    for phrase in ['12/49', '37', '2,696', 'run_linux.py', '--check-only', '--workers 8',
                   'requirements-linux.txt', 'split_plan.json', 'glibc', 'Top-5']:
        assert phrase in text, phrase
    assert f'{evidence["tested_trials"]:,}' in text
    build = json.loads((OUT / 'linux_manual.build.json').read_text())
    assert build['output_sha256']['html'] == hashlib.sha256((OUT / 'linux_manual.html').read_bytes()).hexdigest()
    result = dict(status='PASS', pdf_pages=len(document), embedded_figures=1,
                  html_navigation_elements=0, pdf_link_actions=0, pdf_outline_entries=0,
                  pdf_other_navigation_actions=0, cjk_font_characters=dict(font_counts),
                  completed_animals=12, remaining_animals=37,
                  tested_trials=evidence['tested_trials'], page_structure=pages,
                  visual_status='PENDING: inspect final page images and browser viewports separately')
    (OUT / 'linux_delivery_structure_checks.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    check()
