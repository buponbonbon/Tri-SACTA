from pathlib import Path
html="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>When to stop verification</title>
<style>body{background:#edf3f6;color:#152c42;font:16px/1.5 system-ui;margin:5vw auto;max-width:740px;padding:0 16px}main{background:white;border-top:5px solid #087f72;padding:5%;border-radius:12px}h1{font: bold clamp(28px,5vw,42px) Georgia;margin:12px 0}small,b{color:#087064}select{padding:8px;font:inherit}input{width:100%;accent-color:#087f72}section{margin:25px 0}i{display:block;height:12px;background:#087f72;border-radius:3px}article{background:#edf3f6;margin:5px 0}strong{float:right}footer{font-size:14px;color:#516579}small{font-weight:bold;letter-spacing:1px}</style>
<main><small>TRI-SACTA &nbsp; / &nbsp; AUDIT LAB</small><h1>When to stop verification</h1>
<p>Choose a pilot, then vary the hidden disagreements in a batch of 50. The policy sees only the answers it buys.</p>
<label>Pilot &nbsp;<select id="pilot"></select></label>
<section><label>Hidden disagreements <strong id="count"></strong><input id="slider" type=range min=0 max=50 value=2></label></section>
<h3>Expected share of calls saved</h3><div id="rows"></div>
<footer>Exact forward calculation using stored policy probabilities. Both matched policies allow one disagreement and cap expected excess at 0.05. The third limits breach probability alone. Each scenario fixes a total and averages over random order and stopping. This is a simulation, separate from video inference.</footer></main>
<script>const data=POLICIES;
const $=id=>document.getElementById(id);
for(const k of Object.keys(data)) $('pilot').add(new Option(k,k));
$('pilot').value='Events';
function render(){
 const D=+$('slider').value; $('count').textContent=D+' / 50'; $('rows').innerHTML='';
 for(const [key,title] of [['single','Single look'],['multi','Sequential'],['risk','Sequential · probability only']]){
 const {q,z}=data[$('pilot').value][key];let mass=[1],saved=1,excess=0;
 for(let t=0;t<49;t++){
 let next=Array(t+2).fill(0);
 mass.forEach((a,h)=>{const stop=a*q[t*(t+1)/2+h]*(z?z[t]:1);saved+=stop*(49-t);excess+=stop*Math.max(D-h-1,0);
 const rest=z?a:a-stop;const hit=rest*(D-h)/(50-t);next[h]+=rest-hit;next[h+1]+=hit;});mass=next}
 $('rows').innerHTML+='<section>'+title+'<strong>'+(saved*2).toFixed(2)+'%</strong><article><i style="width:'+saved*2+'%;background:'+({single:'#326aa3',multi:'#087f72',risk:'#ac5c29'})[key]+'"></i></article>Expected excess &nbsp;'+excess.toFixed(4)+'</section>'}
}
$('slider').oninput=$('pilot').onchange=render;render()</script></html>"""
Path('Audit-Lab.html').write_text(html.replace('POLICIES',Path('policies.json').read_text()))
