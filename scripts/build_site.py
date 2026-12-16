"""Build the project website (docs/index.html) from report/report.tex.

The page is the report itself, converted with pandoc, so the website and the PDF
always say the same thing. Figures are embedded, math is MathML, and the page needs
no internet connection. GitHub Pages serves it from the docs/ folder.

    python scripts/build_site.py
"""
import os
import re
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(ROOT, "report", "report.tex")
OUT = os.path.join(ROOT, "docs", "index.html")
REPO = "https://github.com/aliyahyavi/hl-gauss-reproduction"

CSS = """
:root{--fg:#1d1d1f;--muted:#5f6368;--line:#e3e3e8;--accent:#c0392b;--bg:#fff;--card:#f7f7f9}
@media (prefers-color-scheme:dark){:root{--fg:#e8e8ea;--muted:#a0a0a8;--line:#33343a;--bg:#16171b;--card:#1f2026}
 img{background:#fff;border-radius:6px}}
html{background:var(--bg)}
body{max-width:760px;margin:0 auto;padding:2.5rem 1.2rem 5rem;color:var(--fg);background:var(--bg);
 font:17px/1.65 Georgia,'Iowan Old Style','Times New Roman',serif}
h1,h2,h3,h4{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;line-height:1.25}
h1.title{font-size:2.1rem;margin:.2rem 0 .3rem}
p.subtitle{font-size:1.05rem;color:var(--muted);margin:0 0 .4rem}
p.author,p.date{color:var(--muted);margin:.1rem 0;font-family:sans-serif;font-size:.95rem}
h1{font-size:1.6rem;margin-top:3rem;padding-top:1rem;border-top:1px solid var(--line)}
h2{font-size:1.2rem;margin-top:2.2rem}
h3{font-size:1.05rem}
a{color:#2463b5}
figure{margin:2rem 0;text-align:center}
figure img{max-width:100%;height:auto}
figcaption{font-size:.88rem;color:var(--muted);text-align:left;margin-top:.5rem;font-family:sans-serif;line-height:1.5}
table{border-collapse:collapse;margin:1.5rem auto;font-size:.82rem;font-family:sans-serif;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--line);padding:.35rem .55rem;vertical-align:top}
thead th{border-bottom:2px solid var(--fg)}
code{font-size:.85em;background:var(--card);padding:.05em .3em;border-radius:4px}
.v-yes{color:#1e8a3a;font-weight:bold}.v-partly{color:#c46a00;font-weight:bold}.v-no{color:#c0392b;font-weight:bold}
.banner{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:.9rem 1.1rem;
 font-family:sans-serif;font-size:.92rem;margin:1.5rem 0}
nav#TOC{font-family:sans-serif;font-size:.9rem;background:var(--card);border-radius:10px;padding:.6rem 1.2rem;margin:1.5rem 0}
nav#TOC ul{padding-left:1.1rem;margin:.3rem 0}
math{font-size:1.05em}
.footnote{font-size:.85rem}
"""

BANNER = f"""<div class="banner">This page is the web version of my report for the CMP5103 semester project.
The submitted version is the PDF (<a href="report.pdf">report.pdf</a>); both are
built from the same source, <code>report/report.tex</code>. Code, results and instructions to reproduce
every number: <a href="{REPO}">{REPO}</a>.</div>"""

GIF = """<figure><img src="data:image/gif;base64,{b64}" alt="Predicted value histograms over training">
<figcaption>Animation (web version only): the predicted value histogram of one fixed Breakout start state
over training, support [&minus;10, 100]. Every classification head starts at the middle of its support and
slides down to the learned values. Made by <code>scripts/animate.py</code>.</figcaption></figure>"""


def preprocess(tex):
    # verdict macros -> plain markers that survive pandoc, coloured afterwards
    for mac, mark in (("yes", "VERDICTYES"), ("partly", "VERDICTPARTLY"), ("no", "VERDICTNO")):
        tex = re.sub(r"\\" + mac + r"(?![A-Za-z])", mark, tex)
    tex = re.sub(r"\\newcommand\{VERDICT\w+\}\{.*\}\n", "", tex)
    tex = tex.replace(r"\hfill", " ")
    # numbered citations, in the order of the bibliography (as in the PDF)
    keys = re.findall(r"\\bibitem\{([^}]+)\}", tex)
    num = {k: i + 1 for i, k in enumerate(keys)}
    tex = re.sub(r"\s*~?\\cite\{([^}]+)\}",
                 lambda m: " [" + ", ".join(str(num.get(k.strip(), "?")) for k in m.group(1).split(",")) + "]", tex)
    tex = re.sub(r"\\bibitem\{([^}]+)\}", lambda m: f"\n\n[{num[m.group(1)]}] ", tex)
    tex = re.sub(r"\\begin\{thebibliography\}\{[^}]*\}", "", tex)
    tex = tex.replace(r"\end{thebibliography}", "")
    # title and subtitle as separate lines
    tex = re.sub(r"\\title\{\\textbf\{(.*?)\}\\\\\[2pt\]\s*\\large (.*?)\}\n\\author",
                 lambda m: "\\title{" + m.group(1) + "}\n\\subtitle{" + m.group(2).replace("\\\\", " ") + "}\n\\author",
                 tex, flags=re.S)
    # the boxed repository link is replaced by the banner
    tex = re.sub(r"\\begin\{center\}\s*\\fbox.*?\\end\{center\}", "SITEBANNER", tex, flags=re.S)
    tex = tex.replace(r"\\[2pt]", r"\\").replace(r"\\[3pt]", "").replace(r"\\[4pt]", "")
    return tex


def postprocess(html):
    import base64
    html = html.replace("VERDICTYES", '<span class="v-yes">Reproduced</span>')
    html = html.replace("VERDICTPARTLY", '<span class="v-partly">Partly</span>')
    html = html.replace("VERDICTNO", '<span class="v-no">Not reproduced</span>')
    # number only sections and subsections, as in the PDF (pandoc also numbers \paragraph)
    html = re.sub(r'<span class="header-section-number">\d+(\.\d+){2,}</span>\s*', "", html)
    html = re.sub(r"<p>\s*SITEBANNER\s*</p>|SITEBANNER", BANNER, html, count=1)
    gif = os.path.join(ROOT, "figures", "value_hist.gif")
    if os.path.exists(gif):
        b64 = base64.b64encode(open(gif, "rb").read()).decode()
        # after the figure of Extension 2 (the one with the value histogram)
        k = html.rfind("</figure>", 0, html.find("Extension 3"))
        if k > 0:
            html = html[:k + 9] + GIF.format(b64=b64) + html[k + 9:]
    return html


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = os.path.join(ROOT, "report", "_site_tmp.tex")
    open(tmp, "w").write(preprocess(open(TEX).read()))
    css = os.path.join(ROOT, "report", "_site.css")
    open(css, "w").write(CSS)
    try:
        subprocess.run(["pandoc", tmp, "-f", "latex", "-t", "html5", "-s", "--mathml", "--toc", "--toc-depth=2",
                        "--number-sections", "--embed-resources", "--css", css,
                        "--resource-path", os.path.join(ROOT, "figures") + ":" + os.path.join(ROOT, "report"),
                        "--metadata", "pagetitle=Stop Regressing, on a Laptop Budget",
                        "-o", OUT], check=True)
    finally:
        os.remove(tmp), os.remove(css)
    html = postprocess(open(OUT).read())
    open(OUT, "w").write(html)
    pdf = os.path.join(ROOT, "report", "report.pdf")
    if os.path.exists(pdf):  # the same PDF, served by GitHub Pages next to the page
        shutil.copyfile(pdf, os.path.join(os.path.dirname(OUT), "report.pdf"))
    print("wrote", OUT, f"({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
