"""Generate a self-contained HTML viewer for a .tex file (source + outline)."""
import html
import re
import sys
from pathlib import Path

src = Path(sys.argv[1])
out = Path(sys.argv[2])
text = src.read_text(encoding="utf-8")
lines = text.splitlines()

headings = []
for i, ln in enumerate(lines, start=1):
    m = re.match(r"\\(section|subsection)\{(.+?)\}", ln.strip())
    if m:
        level = "sec" if m.group(1) == "section" else "sub"
        headings.append((i, level, m.group(2).replace("\\", "")))

code_lines = []
for i, ln in enumerate(lines, start=1):
    esc = html.escape(ln)
    hl = ""
    if re.match(r"\\(section|subsection|begin|end|documentclass|usepackage)\b", ln.strip()):
        hl = ' class="kw"'
    code_lines.append(
        f'<div class="ln" id="L{i}"><a class="num" href="#L{i}">{i}</a><span{hl}>{esc or "&nbsp;"}</span></div>'
    )

nav = "\n".join(
    f'<a class="{lvl}" href="#L{n}">{html.escape(t)}</a>' for n, lvl, t in headings
)

doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(src.name)}</title>
<style>
  :root {{ --ink:#1b1b1f; --muted:#70707a; --line:#e6e6ec; --accent:#0b5fa5; --bg:#fbfbfd; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font:15px/1.55 -apple-system,"Segoe UI",Roboto,sans-serif; color:var(--ink); background:var(--bg); }}
  .wrap {{ display:flex; min-height:100vh; }}
  aside {{ width:300px; flex:0 0 300px; border-right:1px solid var(--line); padding:18px 14px 40px; position:sticky; top:0; height:100vh; overflow:auto; background:#f5f6f9; }}
  aside h1 {{ font-size:13px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); margin:0 0 4px; }}
  aside .file {{ font-size:12px; color:var(--muted); margin-bottom:14px; word-break:break-all; }}
  aside a {{ display:block; text-decoration:none; color:var(--ink); padding:3px 6px; border-radius:5px; font-size:13px; }}
  aside a:hover {{ background:#e7ecf5; color:var(--accent); }}
  aside a.sec {{ font-weight:640; margin-top:9px; }}
  aside a.sub {{ padding-left:18px; color:#4a4a55; font-size:12.5px; }}
  main {{ flex:1; min-width:0; padding:26px 30px 80px; }}
  header {{ margin-bottom:16px; }}
  header h2 {{ margin:0 0 6px; font-size:19px; }}
  header p {{ margin:0; color:var(--muted); font-size:13px; }}
  pre {{ margin:0; font:12.6px/1.62 "Cascadia Mono",Consolas,"SF Mono",monospace; }}
  .ln {{ display:flex; gap:12px; white-space:pre-wrap; word-break:break-word; }}
  .ln:hover {{ background:#eef2f9; }}
  .num {{ flex:0 0 44px; text-align:right; color:#a6a6b2; text-decoration:none; user-select:none; }}
  .kw {{ color:#8a1f6d; }}
  .ln:target {{ background:#fff4d6; }}
</style></head>
<body><div class="wrap">
<aside>
  <h1>Outline</h1>
  <div class="file">{html.escape(str(src.name))} &middot; {len(lines)} lines</div>
  {nav}
</aside>
<main>
  <header>
    <h2>{html.escape(src.name)}</h2>
    <p>{len(lines)} lines &middot; 6 sections &middot; 7 subsections &middot; source view (click a line number to pin it)</p>
  </header>
  <pre>{''.join(code_lines)}</pre>
</main>
</div></body></html>
"""

out.write_text(doc, encoding="utf-8")
print(f"wrote {out} ({len(doc)} chars, {len(headings)} headings)")
