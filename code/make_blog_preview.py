"""Render the refined Markdown as a local reading preview, with no remote assets."""
from pathlib import Path
import html
import re
import markdown

ROOT=Path(__file__).resolve().parent.parent/'report'
source=(ROOT/'blog-post.md').read_text()
body=markdown.markdown(source,extensions=['fenced_code','sane_lists'])
body=re.sub(r'<p>(<img[^>]+>)</p>\s*<p><em>(Figure \d+\..*?)</em></p>',
            r'<figure>\1<figcaption>\2</figcaption></figure>',body,flags=re.S)
body=re.sub(r'<p>(<img[^>]+fig_cover.png[^>]+>)</p>',r'<figure class="cover">\1</figure>',body)
css='''
*{box-sizing:border-box}html{background:#fff;color:#242424}body{margin:0}
main{max-width:744px;margin:70px auto 100px;padding:0 22px;font:20px/1.72 Georgia,"Times New Roman",serif}
h1,h2,h3{font-family:Arial,"Helvetica Neue",sans-serif;letter-spacing:-.025em;color:#172735;line-height:1.2}
h1{font-size:46px;margin:0 0 18px;font-weight:750}h1+p{font:23px/1.45 Arial,sans-serif;color:#66737c;margin:0 0 24px}
h1+p em{font-style:normal}h1+p+p{font:14px/1.6 Arial,sans-serif;color:#66737c;margin-bottom:30px}
h2{font-size:31px;margin:58px 0 20px}h3{font-size:24px;margin:38px 0 18px}
p{margin:0 0 24px}li{margin:0 0 12px;padding-left:4px}ul,ol{padding-left:25px;margin:22px 0 30px}
a{color:inherit;text-decoration-thickness:1px;text-underline-offset:3px}a:hover{color:#245ad3}
strong{font-weight:700}blockquote{border-left:3px solid #245ad3;margin:36px 0;padding:4px 0 4px 24px;font-style:italic;color:#344759}
blockquote p{margin:0}figure{margin:34px -36px 36px}figure img{display:block;width:100%;height:auto}
figure.cover{margin:30px -140px 42px}figcaption{font:14px/1.55 Arial,sans-serif;color:#66737c;text-align:center;margin:14px 24px 0}
pre{font:13.5px/1.65 Menlo,Consolas,monospace;background:#f5f6f7;padding:22px;overflow:auto;margin:28px 0 30px;border-radius:4px;tab-size:4}
code{font: .78em Menlo,Consolas,monospace;background:#f4f5f5;padding:2px 4px;border-radius:3px}pre code{font:inherit;padding:0;background:none}
@media(max-width:1100px){figure.cover{margin-left:-36px;margin-right:-36px}}
@media(max-width:800px){main{margin-top:35px}figure,figure.cover{margin-left:0;margin-right:0}h1{font-size:39px}}
@media(max-width:520px){main{padding:0 20px;font-size:18px;line-height:1.7;margin-top:28px}h1{font-size:34px;line-height:1.12}h1+p{font-size:20px}h2{font-size:27px;margin-top:44px}h3{font-size:22px}figure,figure.cover{margin-left:-12px;margin-right:-12px}figcaption{font-size:12px;margin-left:8px;margin-right:8px}pre{font-size:12px;padding:16px}blockquote{padding-left:18px}}
@media print{main{margin:0 auto}figure,figure.cover{margin-left:0;margin-right:0}pre{white-space:pre-wrap;overflow:visible}h2,h3,figcaption{break-after:avoid}figure{break-inside:avoid}}
'''
doc=f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Classic GNNs on Industrial Graphs</title><style>{css}</style></head>
<body><main>{body}</main></body></html>'''
(ROOT/'blog-preview.html').write_text(doc)
plain=re.sub(r'```.*?```','',source,flags=re.S).split('## References')[0]
plain=re.sub(r'!\[.*?\]\(.*?\)','',plain)
plain=re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',plain)
print('Prose words before references:',len(plain.split()))
print('Code blocks / line counts:',[len(c.strip().splitlines()) for c in re.findall(r'```python\n(.*?)```',source,re.S)])
print('Images:',len(re.findall(r'!\[',source)))
print('Wrote blog-preview.html')
