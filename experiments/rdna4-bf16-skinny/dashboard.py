"""Generate a self-contained comparison of the two timing passes."""

import csv
import json
from pathlib import Path

with open("baseline.csv") as source:
    rows = list(csv.DictReader(source))
with open("winners.csv") as source:
    tiles = {(r["m"], r["n"], r["k"]): r for r in csv.DictReader(source)}
for r in rows:
    tile = tiles.get((r["m"], r["n"], r["k"]))
    if tile:
        r["tile"] = " × ".join(
            tile[k] for k in ("group_tile_m", "group_tile_n", "stage_k")
        )
doc = r"""<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R9700 · BF16 projection benchmark</title>
<style>
:root{font:15px/1.45 system-ui,sans-serif;color:#152f38;background:#f7f8f6;font-variant-numeric:tabular-nums}
body{max-width:1680px;margin:auto;padding:clamp(12px,2.3vw,42px)}h1{font-size:clamp(26px,3vw,42px);line-height:1.1;margin:8px 0;letter-spacing:-.035em}
small{font-weight:700;letter-spacing:.11em;color:#0f7167}p{margin:8px 0 16px;color:#4c6467}header,section,#bar{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
input,select,button{font:inherit;color:inherit;cursor:pointer}input,select{padding:8px 12px;border:1px solid #b6cbc9;border-radius:5px;background:white}
input{width:min(75vw,270px)}#score{margin-left:auto;font-weight:650}
#pane{max-height:59vh;overflow:auto;position:relative;background:white;border:1px solid #dbe3e2}
table{width:100%;border-spacing:2px;font-size:12px}th{position:sticky;top:0;background:#193945;color:white;padding:7px 4px;z-index:2;font-weight:600}
td{padding:0}td:first-child,th:first-child{position:sticky;left:0;text-align:left;padding:4px 9px;min-width:146px;z-index:1}
td:first-child{background:#eef3f3}th:first-child{z-index:3}
td button{border:0;border-radius:2px;display:block;width:100%;height:32px;min-width:49px;padding:0 2px}
button:hover,button:focus,.picked{outline:2px solid #102730;outline-offset:-2px}
#detail{margin:15px 0;background:white;border:1px solid #dbe3e2;padding:12px 15px;font-size:14px}
#detail b{display:block;margin-bottom:5px}#bar{font-size:13px;color:#506466;margin:12px 0}
#bar i{display:inline-block;width:11px;height:11px;margin-right:4px}footer{color:#52696e;font-size:13px;margin-top:12px}
</style>
<small>AMD RADEON AI PRO R9700 &nbsp; / &nbsp; GFX1201 &nbsp; / &nbsp; BF16</small>
<h1>Projection latency by shape</h1>
<p>Each cell shows the percentage of vLLM latency saved by FlyDSL. Select a cell for timings, model names and the chosen tile.</p>
<header>
<select id="mode" aria-label="Comparison"><option value="base">Starting FlyDSL settings</option><option value="route">Selected route</option></select>
<select id="kind" aria-label="Projection family"><option value="">All projections</option><option value="head">Vocabulary only</option><option value="dense">Dense only</option></select>
<input id="search" type="search" placeholder="Filter by model, N or K" aria-label="Filter shapes">
<span id="score"></span>
</header>
<div id="bar"><span><i style="background:#148476"></i>Lower latency</span><span><i style="background:#ce644a"></i>Higher latency</span><span><i style="background:#e2e9eb"></i>vLLM fallback in selected view</span><span>Columns show M · Rows show N × K</span></div>
<div id="pane"><table><thead id="head"></thead><tbody id="body"></tbody></table></div>
<div id="detail" aria-live="polite"></div>
<footer>Each shape runs on one GPU for screening. Promising cases are checked on the other GPU using new inputs. The selected view uses that second pass and marks vLLM fallbacks with a dash. Figures exclude communication, sampling and JIT compilation. Repeated HIP graph launches can retain weights in cache. The table weights each shape equally. Serving results depend on the workload.</footer>
<script>
const data=DATASET;
const get=id=>document.getElementById(id), fmt=n=>Number(n).toLocaleString('en-US',{maximumFractionDigits:2});
const ms=[...new Set(data.map(r=>+r.m))].sort((a,b)=>a-b), groups=new Map();
for(const r of data){if(!groups.has(r.id))groups.set(r.id,[]);groups.get(r.id).push(r)}
get('head').innerHTML='<tr><th>N × K</th>'+ms.map(m=>'<th>'+m+'</th>').join('')+'</tr>';
function show(r,button){
 document.querySelector('.picked')?.classList.remove('picked');button.classList.add('picked');
 const title=document.createElement('b');title.textContent=r.source+'   ·   M '+r.m+'   ·   N '+r.n+'   ·   K '+r.k;
 const box=get('detail');box.replaceChildren(title);
 let msg='Screen on GPU '+r.gpu+' — vLLM '+fmt(r.vllm_us)+' µs, current FlyDSL '+fmt(r.current_us)+' µs. ';
 if(r.validation_gpu!=='')msg+='Validation on GPU '+r.validation_gpu+' — vLLM '+fmt(r.validation_vllm_us)+' µs, FlyDSL '+fmt(r.validation_flydsl_us)+' µs ('+r.validation_wins+'/24 wins). ';
 msg+= r.route==='vllm'?'Selected vLLM.':'Selected FlyDSL · '+r.tile+' tile.';
 box.append(msg)
}
function draw(){
 const query=get('search').value.toLowerCase().replaceAll(',',''), kind=get('kind').value, routed=get('mode').value==='route';
 const tbody=get('body');tbody.replaceChildren();let total=0,active=0;
 for(const rs of groups.values()){
  const r=rs[0];if((kind&&kind!==r.kind)||![r.source,r.n,r.k].join(' ').toLowerCase().includes(query))continue;
  const tr=tbody.insertRow();tr.insertCell().textContent=fmt(r.n)+' × '+fmt(r.k);
  for(const d of rs){
   const fallback=d.route==='vllm', off=routed&&fallback, gain=Number(routed?d.selected_saved_pct:d.current_saved_pct);
   const b=document.createElement('button'), l=Math.max(34,97-2.6*Math.min(25,Math.abs(gain)));
   b.style.background=off?'#e2e9eb':'hsl('+(gain>=0?'172 55% ':'12 65% ')+l+'%)';b.style.color=l<53&&!off?'white':'#173137';
   b.textContent=off?'–':gain.toFixed(Math.abs(gain)<100?1:0);b.title=d.source+' · M '+d.m;
   b.onclick=()=>show(d,b);tr.insertCell().append(b);total++;if(!fallback)active++;
  }
 }
 get('score').textContent=active.toLocaleString()+' / '+total.toLocaleString()+' use FlyDSL';
 const first=tbody.querySelector('button');if(first)first.click();else get('detail').textContent='No matching projections.'
}
for(const id of ['mode','kind','search'])get(id).oninput=draw;
draw()
</script>"""
Path("benchmark.html").write_text(
    doc.replace(
        "DATASET", json.dumps(rows, separators=(",", ":")).replace("</", "<\\/")
    )
)
