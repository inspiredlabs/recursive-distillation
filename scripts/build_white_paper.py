"""Build the root Markdown manuscript and its vector figure with ReportLab 4.4.10."""
from html import escape
import json
from pathlib import Path
import re

from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/inspiredlabs/recursive-distillation/blob/main/"
W, H = A4
M = 54
WIDTH = W - 2*M
INK, GREEN, MUTED, PALE, RULE, VIOLET = map(HexColor, (
    "#122944", "#00664F", "#425970", "#EBF5F1", "#C6D7DB", "#614298"))
NAME = "recursive-distillation"


def chart():
    runs = json.loads((ROOT/"evidence/depthpro-release.json").read_text())["runs"]
    rows = [runs[0]] + [r for r in runs if r.get("passed")]
    rows.append(next(r for r in runs if r.get("gen") == 6))
    d = Drawing(WIDTH, 170)

    def label(x, y, s, color=INK, anchor="middle", size=9, font="Helvetica"):
        d.add(String(x, y, s, fontSize=size, fontName=font, textAnchor=anchor, fillColor=color))

    label(0, 153, "Compute  /  billion multiply-adds", GREEN, "start", 10, "Helvetica-Bold")
    label(WIDTH, 153, "Shape error  /  % of range", VIOLET, "end", 10, "Helvetica-Bold")
    d.add(Line(0, 23, WIDTH, 23, strokeColor=RULE))
    pts = []
    for i, row in enumerate(rows):
        x, h = WIDTH*(i+.5)/len(rows), row["gmac"]*6
        d.add(Rect(x-19, 23, 38, h, fillColor=HexColor("#CCE8E0" if i<6 else "#E5E8ED"),
                   strokeColor=None))
        label(x, 23+h+4, f'{row["gmac"]:.2f}', GREEN, font="Helvetica-Bold")
        label(x, 8, "Original" if not i else ("6 rejected" if i==6 else f"Step {i}"), MUTED)
        pts.append((x, 23+1700*row["fid_nmae"]))
    d.add(Line(0, 74, WIDTH, 74, strokeColor=VIOLET, strokeDashArray=[3, 3], strokeWidth=.6))
    label(0, 78, "3% limit", VIOLET, "start", 8)
    for a,b in zip(pts, pts[1:]):
        d.add(Line(*a,*b, strokeColor=VIOLET, strokeWidth=1.6))
    for i, (x,y) in enumerate(pts):
        d.add(Circle(x,y,3,fillColor=VIOLET,strokeColor=None))
        label(x,y+(7 if i<3 or i==6 else -14),f'{100*rows[i]["fid_nmae"]:.2f}%',VIOLET,
              size=8.5,font="Helvetica-Bold")
    return d


def rich(s):
    s = escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`([^`]+)`", r'<font name="Courier" size="9.5">\1</font>', s)

    def link(m):
        title, url = m.groups()
        return f'<link href="{url if url.startswith("https://") else BASE+url}" color="#00664F"><u>{title}</u></link>'
    return re.sub(r"\[([^]]+)\]\(([^)]+)\)", link, s)


def page(pdf, source, number, n, fig, scale, draw):
    top = H-63
    if draw:
        pdf.setFillColor(GREEN)
        pdf.setFont("Helvetica-Bold", 8.3)
        pdf.drawString(M, H-37, "SCIENTIFIC WHITE PAPER" if number==1 else "RECURSIVE DISTILLATION")
        pdf.setFillColor(MUTED)
        pdf.setFont("Helvetica", 8.4)
        pdf.drawRightString(W-M, H-37, "ON-DEVICE INFERENCE     /     DEC 2026")
        pdf.setStrokeColor(RULE)
        pdf.setLineWidth(.6)
        for y in (H-46, 43):
            pdf.line(M,y,W-M,y)
        pdf.drawString(M,27,"Scott Phillips     /     Research draft 1.0")
        pdf.drawRightString(W-M,27,f"{number:02d}    /    {n:02d}")
        pdf.bookmarkPage(str(number))
        pdf.addOutlineEntry(source.splitlines()[0].strip("# "), str(number))
    for index, b in enumerate(source.strip().split("\n\n")):
        b = b.strip()
        if not b:
            continue
        font, size, leading, color, after = "Times-Roman", 11.7, 15.25, INK, 9
        if b.startswith("|"):
            rows = [[col.strip() for col in line.strip("|").split("|")] for line in b.splitlines()]
            aligns = [c.endswith(":") for c in rows.pop(1)]
            widths = [max(stringWidth(row[i], "Helvetica-Bold", 9.4) for row in rows)+16
                      for i in range(len(aligns))]
            if sum(widths)>WIDTH:
                raise ValueError(f"Table too wide on page {number}")
            widths[0] += WIDTH-sum(widths)
            table = Table(rows, colWidths=widths)
            props = [("FONTNAME",(0,0),(-1,-1),"Helvetica"),("TEXTCOLOR",(0,0),(-1,-1),INK),
                     ("FONTSIZE",(0,0),(-1,-1),9.4), ("LEADING",(0,0),(-1,-1),11.6),
                     ("TOPPADDING",(0,0),(-1,-1),4.6*scale),("BOTTOMPADDING",(0,0),(-1,-1),4.6*scale),
                     ("BACKGROUND",(0,0),(-1,0),INK),("TEXTCOLOR",(0,0),(-1,0),HexColor("#FFFFFF")),
                     ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
                     ("ROWBACKGROUNDS",(0,1),(-1,-1),[PALE,HexColor("#F7F9FB")]),
                     ("LINEBELOW",(0,-1),(-1,-1),.6,RULE)]
            for i, right in enumerate(aligns):
                if right:
                    props.append(("ALIGN",(i,0),(i,-1),"RIGHT"))
            table.setStyle(TableStyle(props))
            top -= table.wrap(WIDTH,H)[1]
            if draw:
                table.drawOn(pdf,M,top)
            top -= 13*scale
            continue
        if b.startswith("!["):
            top -= fig.height
            if draw:
                renderPDF.draw(fig,pdf,M,top)
            top -= 4
            continue
        if b.startswith("```"):
            lines = b.splitlines()[1:-1]
            top -= 15*len(lines)+14
            if draw:
                pdf.setFillColor(PALE)
                pdf.rect(M,top,WIDTH,15*len(lines)+14,fill=1,stroke=0)
                pdf.setFillColor(GREEN)
                pdf.setFont("Courier-Bold",9.7)
                for i,line in enumerate(reversed(lines)):
                    pdf.drawString(M+11,top+11+15*i,line)
            top -= 11
            continue
        quote = b.startswith("> ")
        if b.startswith("# "):
            font,size,leading,after = "Helvetica-Bold",35,40,6
            b = b[2:]
        elif b.startswith("## "):
            font,size,leading,after = "Helvetica-Bold",21,24,12
            b = b[3:]
            if number==1:
                size,leading,after = 14,17,6
                top -= 7
        elif b.startswith("### "):
            top -= 4*scale
            font,size,leading,color,after = "Helvetica-Bold",13.2,16,GREEN,5
            b = b[4:]
        elif quote:
            font,size,leading,color,after = "Times-Bold",13,17,GREEN,14
            b = b[2:]
        elif number==1 and index in (1,2):
            font,size,leading,color = ("Helvetica",15,19,GREEN) if index==1 else ("Helvetica",9.2,12,MUTED)
        elif b.startswith("*Figure"):
            font,size,leading,color = "Helvetica",9.1,12,MUTED
            b = b.strip("*")
        elif re.match(r"^\d+\. ",b) or b.startswith("[Reproduction"):
            font,size,leading,after = "Helvetica",9.55,12.6,7
        pad = 13 if quote else 0
        style = ParagraphStyle("content",fontName=font,fontSize=size*scale,leading=leading*scale,
                               textColor=color,splitLongWords=False)
        para = Paragraph(rich(b), style)
        height = para.wrap(WIDTH-pad*2,H)[1]
        top -= height
        if draw:
            if quote:
                pdf.setFillColor(GREEN)
                pdf.rect(M,top,2.4,height,stroke=0,fill=1)
            para.drawOn(pdf,M+pad,top)
        top -= after*scale
    return top


def build():
    pages = (ROOT/f"{NAME}.md").read_text(encoding="utf-8").strip().split("\n\n---\n\n")
    fig = chart()
    svg = renderSVG.drawToString(fig)
    svg = svg.replace("<title>...</title>", "<title>Depth Pro 2 S compression by generation</title>")
    svg = svg.replace("<desc>...</desc>", "<desc>Compute falls from 15.11 to 11.69 billion "
                      "multiply-adds before the next cut exceeds the 3% shape error limit.</desc>")
    svg = svg.replace("Helvetica-Bold;", "Helvetica, Arial, sans-serif; font-weight: bold;")
    svg = svg.replace("Helvetica;", "Helvetica, Arial, sans-serif;")
    (ROOT/"evidence/depth-trajectory.svg").write_text(svg, encoding="utf-8")
    pdf = Canvas(str(ROOT/f"{NAME}.pdf"),pagesize=A4,invariant=True)
    pdf.setAuthor("Scott Phillips")
    pdf.setTitle("Recursive Distillation | Does on-device AI need a post-processing step before release?")
    for n, text in enumerate(pages,1):
        for step in range(104,87,-1):
            scale = step/100
            if page(pdf,text,n,len(pages),fig,scale,False) >= 51:
                break
        else:
            raise ValueError(f"Page {n} overflows")
        end = page(pdf,text,n,len(pages),fig,scale,True)
        print(n, f"scale {scale:.2f}, bottom {end:.1f}")
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    build()
