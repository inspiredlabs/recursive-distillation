"""Build the standalone article and its print edition from the root manuscript."""
from pathlib import Path
import json
import re

import mistune
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://github.com/inspiredlabs/recursive-distillation/blob/main/'
SOURCE = ROOT / 'recursive-distillation.md'
FIGURE = ROOT / 'evidence/depth-trajectory.svg'


def plot():
    runs = json.loads((ROOT / 'evidence/depthpro-release.json').read_text())['runs']
    rows = [runs[0]] + [r for r in runs if r.get('passed')]
    rows.append(next(r for r in runs if r.get('gen') == 6))
    pts = [(48 + i*94, 175 - 22*r['fid_nmae']*100) for i,r in enumerate(rows)]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 660 212" aria-labelledby="plot-title plot-desc">',
           '<title id="plot-title">Shape error after each depth network reduction</title>',
           '<desc id="plot-desc">Steps one through five stay within 3 percent. Step six reaches 6.17 percent.</desc>',
           '<g font-family="Georgia, serif" font-size="16" fill="#171717">',
           '<path d="M30 175 H630" stroke="#888"/>',
           '<path d="M30 109 H630" stroke="#555" stroke-dasharray="5 5"/>',
           '<text x="34" y="99">3% limit</text>']
    path = ' '.join(f'{x},{y:.2f}' for x,y in pts)
    svg.append(f'<polyline points="{path}" stroke="#162f50" stroke-width="2" fill="none"/>')
    for i,(x,y) in enumerate(pts):
        value = rows[i]['fid_nmae']*100
        label = 'Original' if not i else (f'Cut {i}' if i<6 else 'Rejected')
        ty = y-12 if i in (0,1,6) else y+23
        svg.extend([f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="#162f50"/>',
                    f'<text x="{x}" y="{ty:.2f}" text-anchor="middle">{value:.2f}%</text>',
                    f'<text x="{x}" y="200" text-anchor="middle">{label}</text>'])
    return '\n'.join(svg+['</g></svg>'])+'\n'


def citation(m):
    ids = m.group(1).split(', ')
    return '[' + ', '.join(f'<a href="#ref-{i}">{i}</a>' for i in ids) + ']'


def render():
    md = mistune.create_markdown(plugins=['table'], escape=True)
    source = SOURCE.read_text(encoding='utf-8').strip()
    svg = plot()
    FIGURE.write_text(svg,encoding='utf-8')
    header,*sections = source.split('\n## ')
    title,subtitle,byline,date,links = header.strip().split('\n\n')
    body = [f'<header><h1>{title[2:]}</h1><p class="subtitle">{subtitle.strip("*")}</p>',
            f'<p class="byline">{byline}</p><p class="date">{date}</p>{md(links)}</header>']
    toc = []
    for section in sections:
        heading, text = section.split('\n',1)
        anchor = 's'+heading.split('.')[0] if heading[0].isdigit() else heading.split()[0].lower()
        toc.append(f'<li><a href="#{anchor}">{heading}</a></li>')
        content = md(text.strip())
        content = content.replace('&lt;sub&gt;', '<sub>').replace('&lt;/sub&gt;', '</sub>')
        if heading == 'References':
            numbers = iter(range(1,100))
            content = re.sub(r'<li>', lambda m: f'<li id="ref-{next(numbers)}">', content)
        else:
            content = re.sub(r'\[(\d+(?:, \d+)*)\]', citation, content)
        content = re.sub(r'<h3>([0-9A]+)\.(\d+)\. ', r'<h3 id="s\1-\2">\1.\2. ', content)
        content = re.sub(r'href="(?!https://|#)', 'href="'+BASE, content)
        content = re.sub(r'<p><img [^>]+></p>\s*<p><em>(Figure .+?)</em></p>',
                         lambda m: '<figure>'+svg+'<figcaption>'+m[1]+'</figcaption></figure>', content)
        content = re.sub(r'<table>(.*?)</table>\s*<p><em>(Table .+?)</em></p>',
                         r'<div class="data"><table><caption>\2</caption>\1</table></div>',content,flags=re.S)
        content = content.replace('<th ', '<th scope="col" ').replace('<th>', '<th scope="col">')
        body.append(f'<section id="{anchor}"><h2>{heading}</h2>\n{content}</section>')
    css = (ROOT/'scripts/article.css').read_text(encoding='utf-8')
    return f"""<!DOCTYPE html>
<html lang="en-GB"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title[2:]} | {subtitle.strip("*")}</title>
<meta name="author" content="Scott Phillips">
<style>{css}</style></head>
<body><nav aria-label="Article contents"><ol>{''.join(toc)}</ol></nav>
<main><article>{''.join(body)}</article></main></body></html>
"""


if __name__ == '__main__':
    page = render()
    (ROOT/'recursive-distillation.html').write_text(page, encoding='utf-8')
    HTML(string=page).write_pdf(ROOT/'recursive-distillation.pdf', pdf_tags=True)
