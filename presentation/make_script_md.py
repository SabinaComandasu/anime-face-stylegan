"""Writes the speaker scripts (script_en.json, script_ro.json) as Markdown, in slide order."""
import json, re, sys
from pathlib import Path
from pptx import Presentation

HERE = Path(__file__).resolve().parent
deck = HERE / (sys.argv[1] if len(sys.argv) > 1 else "anime_face_generation_presentation.pptx")
NOTEBOOK = HERE.parent / "notebooks" / "anime_face_results.ipynb"
HEADINGS = {}
for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
    if cell["cell_type"] == "markdown":
        for line in "".join(cell["source"]).split("\n"):
            m = re.match(r"#{2,3}\s+(\d+(?:\.\d+)?)\.?\s+(.*)", line)
            if m:
                HEADINGS[m.group(1)] = re.sub(r"\s*\(.*?\)$", "", m.group(2))
EXTRA = {"8.6 hours of GPU training": "3.1", "Chibi Studio: live demo": "8"}

slides = []
for s in Presentation(deck).slides:
    texts = [sh.text_frame.text for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
    title = next(t for t in texts if t in json.loads((HERE / "script_en.json").read_text(encoding="utf-8")))
    kicker = texts[0] if texts[0] != title else ""
    slides.append((title, kicker))

UI = {
    "en": ("Presentation script (English)", "Slide", "In the notebook", "script_en.json", "presentation_script.md"),
    "ro": ("Scriptul prezentării (română)", "Slide", "În notebook", "script_ro.json", "presentation_script_ro.md"),
}
for lang, (head, sl, nb, src, out) in UI.items():
    lines_by_title = json.loads((HERE / src).read_text(encoding="utf-8"))
    md = [f"# {head}", ""]
    for n, (title, kicker) in enumerate(slides, 1):
        md.append(f"## {sl} {n}: {title}")
        if kicker:
            md.append(f"*{kicker.replace('  ', ' ')}*")
        m = re.search(r"§\s*(\d+(?:\.\d+)?)", kicker)
        num = m.group(1) if m else EXTRA.get(title)
        if num in HEADINGS:
            md.append(f"\n> {nb}: `{NOTEBOOK.name}` → **{num} {HEADINGS[num]}**")
        md.append("")
        for line in lines_by_title[title]:
            md.append(f"- {line}")
        md.append("")
    (HERE / out).write_text("\n".join(md), encoding="utf-8")
    print(HERE / out)
