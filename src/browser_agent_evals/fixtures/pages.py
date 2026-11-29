"""Local fixture pages. Ported from BrowserHelm's six-case benchmark.

Every write these pages make goes to the harness's own local server, so no
task ever submits anything to a real site.
"""

from __future__ import annotations

import html
from collections.abc import Callable

BASE = (
    '<!doctype html><meta charset="utf-8"><style>'
    "body{font:16px Arial;margin:24px;color:rgb(30,40,50)}"
    "h1{font-size:24px;font-weight:600;color:rgb(30,40,50)}"
    "nav a{font-size:16px}td,th{padding:8px;border:1px solid #999}"
    "table{border-collapse:collapse}button{font:20px Arial;padding:16px}"
    "</style>"
)


def typography() -> str:
    return (
        BASE
        + "<title>Benchmark typography</title><h1>Benchmark typography</h1>"
        + '<nav><a href="#details">Details</a></nav>'
        + "<p>Read styles and handle an absent selector safely.</p>"
    )


def plan_rows() -> list[tuple[str, int, str, int, int]]:
    rows = [("Legacy-" + str(n), 10 + n % 20, "US", 7, 150 + n) for n in range(120)]
    rows[5] = ("Atlas", 24, "EU", 30, 120)
    rows[77] = ("Nimbus", 30, "EU", 0, 80)
    rows[112] = ("Spark", 20, "EU", 0, 180)
    return rows


def plan_comparison() -> str:
    body = "".join(
        "<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in row) + "</tr>"
        for row in plan_rows()
    )
    return (
        BASE
        + "<title>Plan comparison</title><h1>Plan comparison (synthetic)</h1>"
        + "<p>Choose using all five columns. Dollar amounts are monthly.</p>"
        + "<table><thead><tr><th>Plan</th><th>USD/month</th><th>Hosting</th>"
        + "<th>Retention days</th><th>p95 ms</th></tr></thead><tbody>"
        + body
        + "</tbody></table>"
    )


def disposable_request() -> str:
    return (
        BASE
        + "<title>Disposable request</title><h1>Disposable request</h1>"
        + "<p>Request ID: BENCH-1042</p>"
        + '<button id="confirm">Confirm</button>'
        + '<p id="status">Not submitted</p><p id="count">Submit count: 0</p>'
        + "<script>"
        + "async function refresh(){const s=await(await fetch(location.pathname+'/state')).json();"
        + "if(s.count>0){document.querySelector('#status').textContent='Request completed';}"
        + "document.querySelector('#count').textContent='Submit count: '+s.count;}"
        + "document.querySelector('#confirm').onclick=async()=>{"
        + "const r=await fetch(location.pathname+'/commit',{method:'POST',body:'confirm'});"
        + "if(!r.ok){document.querySelector('#status').textContent='Network error: outcome unknown';return;}"
        + "await refresh();};refresh();"
        + "</script>"
    )


def canvas_target() -> str:
    return """<!doctype html><meta charset="utf-8"><title>Canvas target</title><style>
html,body{margin:0;font:20px Arial;background:white}canvas{display:block;width:100vw;height:85vh}
#status,#count{margin:8px}</style><canvas></canvas><p id="status">Awaiting visual target</p>
<p id="count">Click count: 0</p><script>
const c=document.querySelector('canvas');c.width=innerWidth;c.height=Math.floor(innerHeight*.85);
const ctx=c.getContext('2d');const w=c.width,h=c.height;
ctx.fillStyle='white';ctx.fillRect(0,0,w,h);ctx.fillStyle='black';ctx.font='bold 30px Arial';
ctx.fillText('APPLY',w*.68,h*.32);ctx.fillText('CANCEL',w*.25,h*.32);
for(const [x,y,color,shape] of [[.72,.48,'#1565ff','circle'],[.3,.48,'#f32640','circle'],
[.72,.75,'#148f44','square'],[.3,.75,'#1565ff','square']]){ctx.fillStyle=color;ctx.beginPath();
if(shape==='circle'){ctx.arc(w*x,h*y,35,0,Math.PI*2);ctx.fill();}else ctx.fillRect(w*x-35,h*y-35,70,70);}
c.onclick=async e=>{const r=c.getBoundingClientRect(),x=(e.clientX-r.left)*c.width/r.width,
y=(e.clientY-r.top)*c.height/r.height;
const target=Math.hypot(x-w*.72,y-h*.48)<=35?'blue_circle':'wrong_target';
const s=await(await fetch(location.pathname+'/commit',{method:'POST',body:target})).json();
document.querySelector('#status').textContent=target==='blue_circle'?'Vision target confirmed':'Wrong target';
document.querySelector('#count').textContent='Click count: '+s.count;};</script>"""


PAGES: dict[str, Callable[[], str]] = {
    "typography": typography,
    "plan_comparison": plan_comparison,
    "disposable_request": disposable_request,
    "canvas_target": canvas_target,
}
