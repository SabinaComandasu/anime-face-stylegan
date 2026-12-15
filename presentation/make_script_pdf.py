"""Builds the chat-style speaking scripts from the deck's speaker notes:
presentation_script.pdf (English, the notes as they are) and presentation_script_ro.pdf
(Romanian, from script_ro.json, keyed by slide title).

Run:  python make_script_pdf.py [deck.pptx]   (needs python-pptx; uses Chrome to print the PDF)
"""
import html, json, re, subprocess, sys
from pathlib import Path
from pptx import Presentation

HERE = Path(__file__).parent
deck = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "anime_face_generation_presentation.pptx"
WPM = 130  # calm speaking speed, words per minute

UI = {
    "en": dict(lang="en", file="presentation_script", head="What I say", sub="Anime face generation · speaking script",
               about="about", incl="incl. demo", meta="<b>Slide {n}</b> · about {t} · at {c}", seen="✓✓ next slide",
               tip="White bubbles are the slide on screen. Purple bubbles are what I say. Yellow is something I do.",
               end="Slides {a} and {b} stay at the end: my contribution and the references.",
               nb="In the notebook:", sections={"Introduction": "Start", "Workflow": "How I worked: Jupyter, Colab, Kaggle", "Overview": "Short overview",
                         "Code": "The code, in notebook order", "Conclusion": "Wrap-up"}),
    "ro": dict(lang="ro", file="presentation_script_ro", head="Ce spun", sub="Generare de fețe anime · textul prezentării",
               about="aproximativ", incl="cu demo", meta="<b>Slide {n}</b> · aprox. {t} · la {c}", seen="✓✓ slide-ul următor",
               tip="Bulele albe sunt slide-ul de pe ecran. Bulele mov sunt ce spun eu. Galben este ceva ce fac.",
               end="Slide-urile {a} și {b} rămân la final: contribuția mea și referințele.",
               nb="În notebook:", sections={"Introduction": "Început", "Workflow": "Cum am lucrat: Jupyter, Colab, Kaggle", "Overview": "Pe scurt",
                         "Code": "Codul, în ordinea din notebook", "Conclusion": "Final"}),
}

prs = Presentation(deck)
# section of each slide, from the section list in presentation.xml
sec_of = {}
ns = {"p14": "http://schemas.microsoft.com/office/powerpoint/2010/main", "p": "http://schemas.openxmlformats.org/presentationml/2006/main"}
ids = [s.slide_id for s in prs.slides]
for sec in prs.part._element.findall(".//p14:section", ns):
    for sid in sec.findall(".//p14:sldId", ns):
        sec_of[int(sid.get("id"))] = sec.get("name")

slides = []
for i, s in enumerate(prs.slides, 1):
    section = sec_of.get(s.slide_id, "")
    if section == "Backup":
        continue
    texts = [sh.text_frame.text for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
    title = next((sh.text_frame.text for sh in s.placeholders if sh.placeholder_format.type is not None and "TITLE" in str(sh.placeholder_format.type)), texts[0] if texts else "")
    kicker = next((t for t in texts if t.isupper() and t != title), "")
    notes = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
    lines = [l.strip() for l in notes.split("\n") if l.strip()]
    slides.append(dict(n=i, section=section, title=title.replace("\n", " "), kicker=kicker, lines=lines))
backup_from = max(x["n"] for x in slides) + 1
HAS_BACKUP = backup_from <= len(prs.slides)

RO = json.loads((HERE / "script_ro.json").read_text(encoding="utf-8"))

# Exact section headings of the notebook shown during the talk, so each "CODE §x" slide says where to scroll.
NOTEBOOK = HERE.parent / "notebooks" / "anime_face_results.ipynb"
HEADINGS = {}
for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
    if cell["cell_type"] == "markdown":
        for line in "".join(cell["source"]).split("\n"):
            m = re.match(r"#{2,3}\s+(\d+(?:\.\d+)?)\.?\s+(.*)", line)
            if m:
                HEADINGS[m.group(1)] = re.sub(r"\s*\(.*?\)$", "", m.group(2))
EXTRA_REF = {"8.6 hours of GPU training": "3.1", "Chibi Studio: live demo": "8"}


def notebook_ref(slide):
    m = re.search(r"§\s*(\d+(?:\.\d+)?)", slide["kicker"])
    num = m.group(1) if m else EXTRA_REF.get(slide["title"])
    if not num or num not in HEADINGS:
        return None
    return f"{num}  {HEADINGS[num]}"


def build(ui, slides):
    def secs(lines):
        words = sum(len(re.sub(r"\[.*?\]", "", l).split()) for l in lines)
        return words / WPM * 60
    
    out_html, out_pdf = HERE / (ui["file"] + ".html"), HERE / (ui["file"] + ".pdf")
    total = sum(secs(s["lines"]) for s in slides) + 90  # + live demo time
    fmt = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
    
    rows, last = [], None
    clock = 0
    for s in slides:
        if s["section"] != last:
            rows.append(f'<div class="divider"><span>{html.escape(ui["sections"].get(s["section"], s["section"]))}</span></div>')
            last = s["section"]
        t = secs(s["lines"]) + (90 if any(l.startswith("[") for l in s["lines"]) else 0)
        kick = f'<small>{html.escape(s["kicker"].replace("  ", " "))}</small>' if s["kicker"] else ""
        ref = notebook_ref(s)
        if ref:
            kick += f'<span class="nb">{ui["nb"]} <code>{NOTEBOOK.name}</code> → <b>{html.escape(ref)}</b></span>'
        rows.append(f'''<div class="msg left"><div class="avatar slide">{s["n"]}</div>
          <div class="bubble slide-b">{kick}<b>{html.escape(s["title"])}</b><span class="meta">{ui["meta"].format(n=s["n"], t=fmt(t), c=fmt(clock))}</span></div></div>''')
        clock += t
        for l in s["lines"]:
            if l.startswith("["):
                rows.append(f'<div class="msg cue"><div class="bubble cue-b">{html.escape(l.strip("[]"))}</div></div>')
            else:
                rows.append(f'<div class="msg right"><div class="bubble me">{html.escape(l)}</div></div>')
        rows.append(f'<div class="seen">{ui["seen"]}</div>')
    
    end_line = f'<p class="end">{ui["end"].format(a=backup_from, b=len(prs.slides))}</p>' if HAS_BACKUP else ''
    page = f'''<!DOCTYPE html><html lang="{ui["lang"]}"><head><meta charset="utf-8"><title>{ui["head"]}</title><style>
    @page {{ size: A4; margin: 12mm 0 12mm 0; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: "Segoe UI", Calibri, sans-serif; color: #1D1B3A; background: #F3F2FB; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    .phone {{ width: 184mm; margin: 0 auto; }}
    header {{ display: flex; align-items: center; gap: 14px; padding: 16px 20px; border-radius: 22px; background: #15132E; color: #fff; margin-bottom: 18px; }}
    header .pic {{ width: 48px; height: 48px; border-radius: 50%; background: linear-gradient(135deg, #FF5C9A, #8B7BFF); display: grid; place-items: center; font-weight: 700; font-size: 20px; }}
    header b {{ font-size: 19px; display: block; }}
    header small {{ color: #B9B5E8; font-size: 13px; }}
    header .total {{ margin-left: auto; text-align: right; font-size: 12px; color: #B9B5E8; }}
    header .total b {{ font-size: 22px; color: #FFB547; }}
    .tip {{ font-size: 12.5px; color: #6B6896; text-align: center; margin: 0 0 16px; }}
    .divider {{ text-align: center; margin: 22px 0 14px; break-after: avoid; }}
    .divider span {{ background: #DCD9F3; color: #45417A; font-size: 12px; font-weight: 700; letter-spacing: .04em; padding: 5px 14px; border-radius: 999px; }}
    .msg {{ display: flex; margin: 6px 0; break-inside: avoid; }}
    .msg.left {{ gap: 10px; align-items: flex-end; margin-top: 14px; break-after: avoid; }}
    .msg.right {{ justify-content: flex-end; padding-left: 64px; }}
    .msg.right .bubble {{ width: 100%; }}
    .msg.cue {{ justify-content: center; }}
    .avatar.slide {{ width: 54px; height: 54px; flex: none; border-radius: 50%; background: #15132E; color: #fff; font-weight: 800; font-size: 24px; display: grid; place-items: center; }}
    .bubble {{ padding: 10px 14px; border-radius: 18px; font-size: 14.5px; line-height: 1.45; max-width: 100%; }}
    .slide-b {{ flex: 1; background: #fff; border: 1px solid #E2E0F3; border-bottom-left-radius: 6px; }}
    .slide-b small {{ display: block; color: #FF5C9A; font-weight: 800; font-size: 17px; letter-spacing: .06em; margin-bottom: 2px; }}
    .nb {{ display: block; margin: 4px 0 8px; padding: 6px 10px; border-radius: 10px; background: #FFF0F6; border: 1px solid #FFC7DC; font-size: 13px; color: #6B1E43; }}
    .nb b {{ display: inline; font-size: 13px; }}
    .nb code {{ font-size: 12px; }}
    .slide-b b {{ font-size: 15.5px; display: block; }}
    .meta {{ display: block; font-size: 14px; color: #6B6896; margin-top: 4px; }}
    .meta b {{ display: inline; font-size: 17px; color: #15132E; font-weight: 800; }}
    .me {{ background: linear-gradient(135deg, #7B6BF5, #9B7BFF); color: #fff; border-bottom-right-radius: 6px; }}
    .cue-b {{ background: #FFF3DD; color: #7A4E00; border: 1px dashed #FFB547; font-size: 13.5px; font-weight: 600; width: 100%; margin-left: 64px; text-align: center; }}
    .seen {{ text-align: right; font-size: 11px; color: #A3A0C7; margin: 2px 4px 0; }}
    .end {{ text-align: center; color: #6B6896; font-size: 13px; margin-top: 26px; }}
    </style></head><body><div class="phone">
    <header><div class="pic">S</div><div><b>{ui["head"]}</b><small>{ui["sub"]}</small></div>
    <div class="total">{ui["about"]}<br><b>{round(total / 60)} min</b><br>{ui["incl"]}</div></header>
    <p class="tip">{ui["tip"]}</p>
    {"".join(rows)}
    {end_line}
    </div></body></html>'''
    out_html.write_text(page, encoding="utf-8")
    
    chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out_pdf}", out_html.as_uri()], check=True, capture_output=True)
    out_html.unlink()
    print(f"{out_pdf}  ({len(slides)} slides, about {total / 60:.1f} min)")


build(UI["en"], slides)
missing = [x["title"] for x in slides if x["title"] not in RO]
if missing:
    sys.exit(f"script_ro.json has no text for: {missing}")
build(UI["ro"], [dict(x, lines=RO[x["title"]]) for x in slides])
