"""Usage (from GroupX_Code, after tools/report_assets.py and tools/allocation_evidence.py):
    python tools/build_report_tex.py  [root] [outdir]

Build the LaTeX edition of the report (Group9_Report.tex + charts/ + fonts/) in outdir
(default report_assets/latex). It is generated from the same source as the Word edition:
the data loading, worked-example asserts and every section of tools/build_report_v2.py are
executed here with LaTeX output helpers in place of the python-docx ones, so the two editions
cannot drift apart. Only the cover and the page header/footer are written separately below.

Compile with XeLaTeX (the fonts ship in fonts/, so no system fonts are needed):
    latexmk -xelatex Group9_Report.tex      (or run xelatex twice, for the table of contents)
On Overleaf: upload the folder as a zip, then Menu -> Compiler -> XeLaTeX."""
from __future__ import annotations
import re, shutil, sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else ROOT / "report_assets" / "latex"
SRC = (Path(__file__).resolve().parent / "build_report_v2.py").read_text(encoding="utf-8")
TEXNAME = "Group9_Report.tex"


def _cut(start, end):
    return SRC[SRC.index(start): SRC.index(end)]


prelude = SRC[: SRC.index("\ndoc = Document()")]                    # imports, data, worked-example asserts, constants, TEAM
lambdas = _cut("\npct = lambda", "\n# ------------------------------------------------------------------ header / footer")
body = _cut("\n# ================================================================== 1 EXECUTIVE SUMMARY", "\ndoc.save(OUTFILE)")

ns: dict = {"__name__": "build_report_v2"}
sys.argv = [sys.argv[0], str(ROOT)]                                    # the prelude reads argv[1] as the root
exec(compile(prelude, "build_report_v2.py", "exec"), ns)

L: list[str] = []                                                      # LaTeX body lines
COLOR = {"NAVY": "navy", "BLUE": "accent", "INK2": "ink2", "MUTED": "muted"}

# ------------------------------------------------------------------ text helpers
_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def esc(s, brk=True):
    out = []
    for ch in str(s):
        e = _ESC.get(ch, ch)
        if brk and ch in "_/": e += r"\allowbreak{}"                    # long file names may wrap after _ or /
        out.append(e)
    s = "".join(out)
    while "--" in s: s = s.replace("--", "-{}-")                       # keep "--modules" as two hyphens
    return s.replace("\n", r"\newline ")


def rich(text, brk=True):
    """**bold** segments, as in the Word builder."""
    return "".join((rf"\textbf{{{esc(seg, brk)}}}" if i % 2 else esc(seg, brk)) for i, seg in enumerate(str(text).split("**")) if seg)


def colour(c):
    for k, v in COLOR.items():
        if c is not None and c == ns[k]: return v
    return None


def size_cmd(size):
    if size is None: return ""
    return r"\large" if size >= 13 else "" if size >= 10.5 else r"\small" if size >= 9.5 else r"\footnotesize" if size >= 8.5 else r"\scriptsize"


SLASH = r"\texorpdfstring{/\allowbreak{}}{/}"                            # breakable "/" in headings, plain "/" in bookmarks


class _Any:                                                            # absorbs attribute writes on returned "tables"
    def __setattr__(self, k, v): pass


# ------------------------------------------------------------------ the python-docx helpers, re-implemented for LaTeX
class _Doc:
    def add_heading(self, text, level):
        cmd = {1: "section", 2: "subsection", 3: "subsubsection"}[level]
        if level == 1: L.append(r"\clearpage")
        L.append(rf"\{cmd}{{{rich(text, brk=False).replace('/', SLASH)}}}")

    def __getattr__(self, name):
        raise AttributeError(f"build_report_tex: the report body uses doc.{name}, which has no LaTeX equivalent yet")


def para(text="", bold_lead=None, size=None, color=None, italic=False, align=None, after=None):
    if not text and not bold_lead: L.append(r"\medskip"); return _Any()
    s = (rf"\textbf{{{esc(bold_lead)}}}" if bold_lead else "") + rich(text)
    if italic: s = rf"\textit{{{s}}}"
    if colour(color): s = rf"\textcolor{{{colour(color)}}}{{{s}}}"
    s = f"{{{size_cmd(size)} {s}\\par}}" if size_cmd(size) else s + r"\par"
    L.append(rf"\begin{{center}}{s}\end{{center}}" if align == ns["WD_ALIGN_PARAGRAPH"].CENTER else s)
    return _Any()


def bullets(items, size=None):
    L.append(r"\begin{itemize}" + (size_cmd(size) or ""))
    L.extend(rf"  \item {rich(it)}" for it in items)
    L.append(r"\end{itemize}")


def numbered(items):
    L.append(r"\begin{enumerate}")
    L.extend(rf"  \item {rich(it)}" for it in items)
    L.append(r"\end{enumerate}")


H0 = r"\hspace{0pt}"                          # lets TeX hyphenate a body cell's first word (not used in header cells)


def table(header, rows, widths, size=9, bold_first=False, zebra=True, align_right=(), left=False):
    scale = min(1.0, 16.9 / sum(widths))
    al = lambda j: r"\raggedleft" if j in align_right else r"\raggedright"
    spec = "".join(rf">{{{al(j)}\arraybackslash}}p{{{w * scale - 0.3:.2f}cm}}" for j, w in enumerate(widths))
    L.append(rf"\begingroup{size_cmd(size)}" + (r"\setlength{\LTleft}{0pt}\setlength{\LTright}{\fill}" if left else ""))
    L.append(rf"\begin{{longtable}}{{{spec}}}")
    L.append(r"\hline\rowcolor{navy}" + " & ".join(rf"\textcolor{{white}}{{\textbf{{{rich(h)}}}}}" for h in header) + r" \\")
    L.append(r"\endhead")
    for i, r in enumerate(rows, start=1):
        cells = [H0 + (rich(v) if "**" in str(v) else (rf"\textbf{{{esc(v)}}}" if bold_first and j == 0 else esc(v))) for j, v in enumerate(r)]
        L.append((r"\rowcolor{zebra}" if zebra and i % 2 == 0 else "") + " & ".join(cells) + r" \\ \hline")
    L.append(r"\end{longtable}\endgroup")
    return _Any()


def callout(title, text, fill=None):
    L.append(r"\begin{callout}")
    L.append(rf"{{\color{{navy}}\textbf{{{esc(title)}}}}}\par")
    L.extend(rf"{rich(line)}\par" for line in (text if isinstance(text, list) else [text]))
    L.append(r"\end{callout}")


def figure(name, caption, width=16.0):
    assert (ns["CH"] / f"{name}.png").exists(), name
    L.append(r"\par\noindent\begin{minipage}{\linewidth}\centering")
    L.append(rf"\includegraphics[width={min(width, 16.9):.1f}cm,height=0.62\textheight,keepaspectratio]{{charts/{name}.png}}\par\vspace{{2pt}}")
    L.append(rf"{{\footnotesize\itshape\color{{muted}}{esc(caption)}\par}}")
    L.append(r"\end{minipage}\par\medskip")


def source(text):
    L.append(rf"\nopagebreak{{\scriptsize\sloppy\color{{muted}}\textbf{{Evidence:}} {esc(text)}\par}}")


def code(text):
    assert r"\end{Verbatim}" not in text
    lines = text.strip("\n").split("\n")
    fs = r"\footnotesize" if max(map(len, lines)) <= 108 else r"\scriptsize"   # Verbatim never wraps: ~113 / ~130 characters fit
    L.append(r"\begin{codebox}")
    L.append(rf"\begin{{Verbatim}}[fontsize={fs}]")
    L.extend(lines)
    L.append(r"\end{Verbatim}")
    L.append(r"\end{codebox}")


def kpis(items):
    w = 16.9 / len(items) - 0.3
    L.append(r"\par\noindent{\setlength{\tabcolsep}{0.15cm}\renewcommand{\arraystretch}{1.35}%")
    L.append(rf"\begin{{tabular}}{{@{{}}*{{{len(items)}}}{{>{{\columncolor{{calloutbg}}\raggedright\arraybackslash}}p{{{w:.2f}cm}}}}@{{}}}}")
    L.append(" & ".join(rf"{{\Large\color{{navy}}\textbf{{{esc(v)}}}}}" for v, _ in items) + r" \\[-2pt]")
    L.append(" & ".join(rf"{{\footnotesize\color{{ink2}}{esc(lab)}}}" for _, lab in items) + r" \\")
    L.append(r"\end{tabular}}\par\bigskip")


def page_break(force=False):
    if force: L.append(r"\clearpage")


ns.update(doc=_Doc(), para=para, bullets=bullets, numbered=numbered, table=table, callout=callout,
          figure=figure, source=source, code=code, kpis=kpis, page_break=page_break)
exec(compile(lambdas, "build_report_v2.py", "exec"), ns)

# ------------------------------------------------------------------ cover (mirrors the Word cover)
GROUP, TEAM = ns["GROUP"], ns["TEAM"]
L.append(r"\begin{titlepage}\vspace*{2.2cm}")
L.append(r"{\small\color{accent}NOVAFIN GROUP \,|\, COURSE CAPSTONE\par}\vspace{8pt}")
L.append(r"{\fontsize{24}{30}\selectfont\raggedright\color{navy}Machine Learning for Enterprise Financial Strategy, Risk \& Capital Allocation\par}\vspace{10pt}")
L.append(r"{\large\color{ink2}Detailed report and code guide — how NovaFin should deploy ₹1,000 crore of incremental capital\par}\vspace{18pt}")
kpis([("₹1,000 cr", "Board capital, eight envelopes"), ("₹58.1 cr", "First-stage release, gated"), ("₹2.2 cr", "Expected loss on first stage"), ("9", "Official modules, one decision chain")])
L.append(rf"\vspace{{14pt}}{{\Large\color{{navy}}\textbf{{{esc(GROUP)}}}\par}}\vspace{{2pt}}")
table(["Team member", "Student ID"], [[n, i] for n, i in TEAM], [6.0, 3.5], size=10.5, left=True)
L.append(r"{\small\color{muted}December 2026 \,·\, Version 2 (supersedes GroupX\_Report\_Detailed\_Verified.pdf)\par}\vspace{4pt}")
L.append(r"{\scriptsize\color{muted}All datasets are synthetic and for educational use. Monetary dataset fields are INR lakh unless column context "
         r"indicates otherwise (per-unit quote prices; loan balances); Board capital is INR crore (1 crore = 100 lakh). Random seed 42 throughout.\par}")
L.append(r"\end{titlepage}")
L.append(r"\tableofcontents")

# ------------------------------------------------------------------ every section of the report
exec(compile(body, "build_report_v2.py", "exec"), ns)

PREAMBLE = r"""% !TeX program = xelatex
% NovaFin Group Capstone, Group 9: detailed report and code guide (LaTeX edition).
% Generated by tools/build_report_tex.py from the same source as the Word edition; edit that script, not this file.
% Compile with XeLaTeX: latexmk -xelatex Group9_Report.tex  (fonts are in fonts/, charts in charts/).
\documentclass[10pt,a4paper]{article}
\usepackage[a4paper,left=2cm,right=2cm,top=2.1cm,bottom=2.0cm,headsep=0.45cm,footskip=0.8cm]{geometry}
\usepackage{fontspec}
\setmainfont{DejaVuSans}[Path=fonts/, Extension=.ttf, Scale=0.92, BoldFont=DejaVuSans-Bold, ItalicFont=DejaVuSans-Oblique, BoldItalicFont=DejaVuSans-BoldOblique]
\setmonofont{DejaVuSansMono}[Path=fonts/, Extension=.ttf, Scale=0.86, BoldFont=DejaVuSansMono-Bold, ItalicFont=DejaVuSansMono-Oblique, BoldItalicFont=DejaVuSansMono-BoldOblique]
\usepackage[table]{xcolor}
\definecolor{navy}{HTML}{13293D}\definecolor{accent}{HTML}{1C5CAB}\definecolor{ink2}{HTML}{52514E}\definecolor{muted}{HTML}{898781}
\definecolor{zebra}{HTML}{F4F4F1}\definecolor{calloutbg}{HTML}{EAF2FC}\definecolor{codebg}{HTML}{F2F2EF}\definecolor{rule}{HTML}{D9D8D2}
\usepackage{graphicx,array,longtable,fancyvrb,enumitem,fancyhdr}
\usepackage[breakable,skins]{tcolorbox}
\usepackage{titlesec}
\usepackage[hidelinks,bookmarksnumbered=false]{hyperref}
\hypersetup{pdftitle={NovaFin Group Capstone: Machine Learning for Enterprise Financial Strategy, Risk and Capital Allocation}, pdfauthor={Group 9}}

\setlength{\parindent}{0pt}\setlength{\parskip}{4pt plus 1pt}\linespread{1.05}\emergencystretch=3em
\setcounter{secnumdepth}{0}\setcounter{tocdepth}{2}
\titleformat{\section}{\normalfont\fontsize{16}{20}\selectfont\raggedright\color{navy}}{}{0pt}{}
\titleformat{\subsection}{\normalfont\fontsize{12.5}{15}\selectfont\raggedright\color{navy}}{}{0pt}{}
\titleformat{\subsubsection}{\normalfont\fontsize{11}{13}\selectfont\raggedright\color{accent}}{}{0pt}{}
\titlespacing*{\section}{0pt}{0pt}{6pt}\titlespacing*{\subsection}{0pt}{12pt}{4pt}\titlespacing*{\subsubsection}{0pt}{9pt}{3pt}
\setlist{itemsep=2pt,topsep=2pt,parsep=0pt,leftmargin=1.4em}
\setlength{\LTpre}{3pt}\setlength{\LTpost}{6pt}\setlength{\tabcolsep}{0.15cm}\renewcommand{\arraystretch}{1.25}\arrayrulecolor{rule}
\newtcolorbox{callout}{enhanced,breakable,colback=calloutbg,colframe=calloutbg,boxrule=0pt,arc=0pt,left=8pt,right=8pt,top=6pt,bottom=6pt,
  borderline west={2.5pt}{0pt}{accent},before skip=6pt,after skip=8pt,parbox=false}
\newtcolorbox{codebox}{enhanced,breakable,colback=codebg,colframe=codebg,boxrule=0pt,arc=0pt,left=6pt,right=6pt,top=3pt,bottom=3pt,before skip=4pt,after skip=8pt}

\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}\setlength{\headheight}{14pt}
\fancyhead[L]{\scriptsize\color{muted}NovaFin Group Capstone \,·\, ML-driven financial strategy, risk \& decision support}
\fancyfoot[R]{\scriptsize\color{muted}""" + esc(GROUP) + r""" \,·\, synthetic educational data \,·\, page \thepage}

\begin{document}
"""

OUT.mkdir(parents=True, exist_ok=True)
(OUT / TEXNAME).write_text(PREAMBLE + "\n".join(L) + "\n\\end{document}\n", encoding="utf-8")
for sub in ("charts", "fonts"): (OUT / sub).mkdir(exist_ok=True)
for png in sorted(set(re.findall(r"charts/([\w-]+)\.png", "\n".join(L)))): shutil.copy2(ns["CH"] / f"{png}.png", OUT / "charts" / f"{png}.png")
import matplotlib                                                       # DejaVu fonts ship with matplotlib (free licence, copied alongside)
TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for f in ["DejaVuSans", "DejaVuSans-Bold", "DejaVuSans-Oblique", "DejaVuSans-BoldOblique",
          "DejaVuSansMono", "DejaVuSansMono-Bold", "DejaVuSansMono-Oblique", "DejaVuSansMono-BoldOblique"]:
    shutil.copy2(TTF / f"{f}.ttf", OUT / "fonts" / f"{f}.ttf")
shutil.copy2(TTF / "LICENSE_DEJAVU", OUT / "fonts" / "LICENSE_DEJAVU")
(OUT / "latexmkrc").write_text("$pdf_mode = 5;   # XeLaTeX (fontspec)\n", encoding="utf-8")
(OUT / "README.md").write_text(f"""# {GROUP} report: LaTeX edition

`{TEXNAME}` is the LaTeX edition of the NovaFin capstone report (same content as the Word edition).
It needs **XeLaTeX** (it uses `fontspec`); pdfLaTeX will not work.

- **Overleaf:** New Project → Upload Project → choose this zip. Then Menu → Compiler → **XeLaTeX**, and Recompile.
- **Local TeX (TeX Live or MiKTeX):** `latexmk -xelatex {TEXNAME}`, or run `xelatex {TEXNAME}` twice so the contents page fills in.

`charts/` holds the 18 figures and `fonts/` the DejaVu fonts (free licence in `fonts/LICENSE_DEJAVU`), so no system fonts are needed.
Generated by `tools/build_report_tex.py` in the code package; change that script rather than editing the .tex by hand.
""", encoding="utf-8")
print("saved", OUT / TEXNAME, "lines", len(L))
