'use strict';

// 自绘星球、航天员和学习主题插画。所有几何图形均内置。
const ink='#192e4b', orange='#ff702e', blue='#4385eb';
const brand=`<svg class="logo" viewBox="0 0 54 49" aria-hidden="true" fill="none" stroke="${ink}" stroke-linecap="round"><g transform="rotate(-32 26 25)"><ellipse cx="26" cy="25" rx="26" ry="6.3" stroke-width="2.9"/><circle cx="26" cy="25" r="17.6" fill="#ff7434" stroke-width="2.7"/><path d="M11 29A16.6 16.6 0 0 0 42 21Q32 35 11 29" fill="#f34e25" stroke="none"/><path d="M11 30Q24 33 42 30" stroke="white" stroke-width="3.6"/><path d="M0 25a26 6.3 0 0 0 52 0" stroke-width="2.9"/><path d="M17 18Q20 14 25 14" stroke="#fff4d8" stroke-width="3"/></g><path d="M44 2l1.3 4.6L50 8l-4.7 1.1L44 14l-1.5-4.9L38 8l4.5-1.4Z" fill="${ink}" stroke-linejoin="round"/></svg>`;
function twinkle(x,y,s=6,color=ink){return `<path d="M${x} ${y-s}q0 ${s} ${s*.83} ${s}q${-s*.83} 0 ${-s*.83} ${s}q0 ${-s} ${-s*.83} ${-s}q${s*.83} 0 ${s*.83} ${-s}Z" stroke="${color}" stroke-width="1.4" stroke-linejoin="round" fill="${color}"/>`}
function helmet(x,y,size,tilt=0){return `<g transform="translate(${x} ${y}) scale(${size}) rotate(${tilt} 50 44)" stroke="${ink}" stroke-width="2.9" stroke-linecap="round" stroke-linejoin="round">
 <path d="M15 26Q5 20 9 8" fill="none"/><circle cx="9" cy="6" r="4.8" fill="${orange}" stroke-width="2.5"/>
 <path d="M5 45C5 20 25 5 51 5C79 4 96 20 96 46Q97 86 49 85Q4 86 5 45Z" fill="#fffdfa"/>
 <path d="M8 48Q14 70 43 71Q66 74 94 57Q87 85 48 83Q8 82 8 48" stroke="none" fill="#bed9f9"/>
 <path d="M35 36Q43 21 67 21Q92 20 99 39Q103 56 91 66Q80 75 57 73Q29 71 30 51Q30 42 35 36Z" fill="#9cbce8" stroke-width="2.5"/>
 <path d="M39 35Q48 25 69 25Q95 24 97 44Q101 64 82 68Q62 74 43 65Q26 55 39 35Z" fill="#172e50" stroke-width="2"/>
 <path d="M37 45Q43 25 71 27L61 37Q44 37 37 45M44 64Q63 63 94 44Q99 68 74 68Z" stroke="none" fill="#2d507c"/>
 <path d="M42 41Q46 34 54 33M60 32l1.2-.2" fill="none" stroke="#fff" stroke-width="3.9"/>
 <path d="M63 46v6M85 44v6" stroke="#e7f9ff" stroke-width="4.6"/><path d="M71 55q3 3.5 7-.5" fill="none" stroke-width="2.4" stroke="#e7f9ff"/>
 <path d="M56 55l4-.3M88.5 52.5l4-.4" stroke="#ff9566" stroke-width="2.6"/>
 <rect x="3" y="35" width="21" height="27" rx="8" fill="#e3efff"/><path d="M9 40l3 16M14 40l3 16" stroke="#99b7e7" stroke-width="2"/>
 <rect x="11" y="34" width="15" height="27" rx="6" fill="#ff8241"/><path d="M16 40v10" stroke="#ffcd85" stroke-width="2.2"/>
 <path d="M28 20Q35 14 44 14" fill="none" stroke="#c1d9f6" stroke-width="3.5"/></g>`}
function smallAvatar(){return `<svg viewBox="0 0 64 64" aria-hidden="true" style="display:block"><circle cx="32" cy="32" r="32" fill="#ffddba"/><path d="M12 63Q13 44 30 45Q45 41 53 63" fill="white" stroke="${ink}" stroke-width="2"/>${helmet(3,5,.56,-8)}</svg>`}
function explorer(){return `<g transform="translate(154 29) scale(1.12)" stroke="${ink}" stroke-linecap="round" stroke-linejoin="round" stroke-width="3">
 <ellipse cx="45" cy="169" rx="65" ry="7" fill="#648bcd" opacity=".5" stroke="none"/>
 <path d="M7 82Q15 74 30 81L37 126L2 127Q-7 125-7 119L-8 93Q-7 83 7 82Z" fill="#688dcd"/>
 <path d="M-6 96h28v11H-6" fill="#ffa34e"/>
 <path d="M37 115C40 132 47 137 60 144L77 157L88 136L70 122L65 103" fill="#eff6ff"/>
 <path d="M51 130q14 16 27 18l-5 8-23-15Z" fill="#b6cff1" stroke="none"/>
 <path d="M76 132l12 8-9 15-14-11Z" fill="${orange}"/>
 <path d="M75 151l13-15q8 3 6 13q16 5 12 16l-2 4H77q-9-1-8-10Z" fill="#fff"/><path d="M71 161l35 2-2 6H77q-7 0-6-8" fill="#86abdf"/><path d="M88 151h6" stroke-width="2"/>
 <path d="M20 105L9 144l25 10 22-37" fill="#fffdfa"/>
 <path d="M22 106L11 141l9 3q-1-15 11-20l15 3 4-10Z" fill="#bfdafa" stroke="none"/>
 <path d="M11 134l27 8-4 10-26-8z" fill="${orange}"/>
 <path d="M6 143l29 7q4 1 4 7 7 3 5 12l-2 2H5q-8 0-6-9Z" fill="#fff"/><path d="M-1 162q25 5 45 2l-2 7H5q-7 0-6-9" fill="#86abdf"/><path d="M31 154l7 2M28 158l7 2" stroke-width="1.6"/>
 <path d="M60 79q15-4 30 1l16-7 10 14q-13 17-46 16" fill="#fffdfa"/>
 <path d="M77 92q17 4 32-11l6 5q-14 17-45 16" fill="#bed8f3" stroke="none"/>
 <path d="M95 78l10-6 10 15-12 7Z" fill="#ff803c"/>
 <path d="M105 72q-1-4 3-4 3-1 7 2l12-12q8-6 10 1l-8 11 9-2q6-1 5 5 1 3-4 5l-15 8-9 1Z" fill="#fff"/><path d="M121 75l8-5M135 76l6-3" fill="none" stroke-width="1.7"/>
 <path d="M34 68l39 4q12 8 4 27l-4 20q-22 9-55-3l-2-25Z" fill="#fffefa"/>
 <path d="M34 76l15 3q-7 19-13 25l38 7-2 7q-28 6-52-3l1-21Z" fill="#bfdaf8" stroke="none"/>
 <path d="M17 108q24 7 57 6l-1 7q-32 5-56-5Z" fill="#708fc2"/>
 <path d="M53 91l17 2-2 12-17-2Z" stroke-width="1.8" fill="#cbe2ff"/><path d="M55 97h3" stroke="${orange}"/><path d="M62 98h2" stroke-width="2"/>
 <path d="M26 75q-14 0-21 12l-11 21 14 8 19-14q11-7 8-18Z" fill="#fff"/>
 <path d="M4 100l12 4 14-17q3 8-5 14l-17 13-10-6Z" fill="#b9d6f9" stroke="none"/>
 <path d="M-5 98l21 10-6 11-21-11Z" fill="${orange}"/>
 <path d="M-10 108q-8 1-10 11l5 8q8 4 13-4l4-2q6 3 9-3Z" fill="#fff"/>
 <path d="M28 74q11 11 47 11" stroke-width="9" fill="none"/><path d="M28 74q11 11 47 11" stroke="#91b6ed" stroke-width="4.2" fill="none"/>
 ${helmet(-3,-4,1.04,-4)}
 </g>`}
function skyCloud(x,y,k=1){return `<g transform="translate(${x} ${y})scale(${k})" stroke="#82addc" stroke-width="1.25" stroke-linecap="round" fill="#fff" opacity=".93"><path d="M3 29q-5-12 12-13Q18 0 36 1q16 1 18 16 17-4 21 12Z"/><path d="M-6 29h18m58 0h14M28 35h33M10 35h5"/></g>`}
function temple(x,y,k){return `<g transform="translate(${x} ${y})scale(${k})" fill="#739ed2" stroke="#618fc7" stroke-linejoin="round" stroke-width="1.3"><path d="M0 0v13M-34 49v44h68V49" fill="#aac9f0"/><circle cy="10" r="3.6" fill="#ffd494"/>
 ${[0,1,2].map((n)=>`<g transform="translate(0 ${14+n*23})scale(${.65+n*.18} .85)"><path d="M-35 12h70v33h-70z" fill="#a1bfe4"/><path d="M-25 25v19M25 25v19M-12 25v19M12 25v19M0 25v19" stroke-width="4"/><path d="M-50 23Q-31 24 0 -4Q26 21 50 23Q0 32-50 23Z"/><path d="M-42 27Q0 34 42 27" stroke="white" opacity=".8"/></g>`).join('')}<path d="M-48 95H48v7h-96Zm-11 9H59v8H-59Z" fill="#e5f2ff"/></g>`}
function ballSVG(x,y,r,rot=0,opacity=1){
 return `<g transform="translate(${x} ${y})rotate(${rot})scale(${r/16})" opacity="${opacity}" stroke="#263b58" stroke-width="2.1" fill="none"><circle r="16" fill="#ff8035"/><path d="M-14 4Q1 16 15-5A15 15 0 0 1-14 4" fill="#f05221" stroke="none"/><path d="M-15-3Q0-12 14-4M-4-15Q14-3 6 14M-15 2Q-11 0-8 13M-11-11Q-5 5 15 5" stroke-width="1.4"/><path d="M-10-7Q-7-11-3-11" stroke="#ffdc94" stroke-width="2.8" stroke-linecap="round"/></g>`
}
function homeSky(){
 return `<svg class="home-sky" viewBox="0 0 766 325" preserveAspectRatio="xMaxYMax meet" aria-hidden="true">
  <defs>
   <linearGradient id="landFade"><stop stop-color="#a9cdf8" stop-opacity="0"/><stop offset=".22" stop-color="#a9cdf8"/></linearGradient>
   <pattern id="lines" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M-2 7L7-2M4 9l5-5" stroke="#3a6bab" stroke-width="1.2" opacity=".46"/></pattern>
   <linearGradient id="ground"><stop stop-color="#9abcee" stop-opacity="0"/><stop offset=".34" stop-color="#97b9e9"/><stop offset="1" stop-color="#6a97db"/></linearGradient>
  </defs>
  ${skyCloud(16,142,.82)}${skyCloud(599,44,1.1)}${skyCloud(406,135,.63)}
  <g stroke="#6695d4" fill="none" stroke-width="1.7" stroke-linecap="round"><path d="M516 74q6-3 11 4 3-9 9-10m7-5q3-2 6 2 4-6 7-6M60 84q4-1 8 4 5-8 9-7"/></g>
  <path d="M-20 303L111 234l101 13 105-44 26 15 63-39 51 37 28-7 49 25 102-44 32 13 66-49 48 26v159H-20" fill="url(#landFade)" opacity=".7"/>
  <path d="M367 203l39-24 40 29-31-9-8 3-10-7-13 8-3-4ZM698 181l36-27 31 17-19-4-13 9-6-6Z" fill="#f0f7ff"/>
  <path d="M220 268l75-34 41 4 30 9 42-10 11 3 21 8 21 1 14-11 19-2 10-11 19 10 40 14 54-25 38 12 27-9 35-19 58-9v137H211" fill="#92b8eb"/>
  <g fill="#84acdd"><path d="M311 252v-22h15v-15h12v28h18v12h6v-24h22v15h8v-23h13v54H308m33-29v-58h4v-36h2v36h4v58" opacity=".73"/><path d="M337 187h18l-5 12h-9Z"/><path d="M676 252v-23h30v-13h24v21h12v-48h27v82h-93Z"/></g>
  ${temple(541,164,.94)}
  <path d="M182 270q101-21 208-15t177 9q134-23 208-23v100H172" fill="#6897d7" opacity=".75"/>
  <path d="M-22 324Q300 276 495 277L783 262V340H-22" fill="url(#ground)"/>
  <g stroke="#3a6091" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.1">
    <path d="M397 297q148-47 365-28l51 63H372Z" fill="#b7d4fc"/>
    <path d="M509 324q110-47 261-38v48H509" stroke="none" fill="#8bb0e7"/>
    <path d="M715 268l2-53" fill="none" stroke="${ink}"/><path d="M717 216q17 1 33 11l-33 8Z" fill="${orange}" stroke="${ink}"/>
    <path d="M696 268q21 4 37 0" stroke-width="1.8" fill="none"/>
  </g>
  <g stroke="#5e87c1" fill="#d6e8ff"><ellipse cx="579" cy="306" rx="14" ry="3"/><ellipse cx="557" cy="314" rx="6" ry="1.8"/><ellipse cx="444" cy="290" rx="9" ry="2"/><path d="M661 304l8-7 15 5 7 6h-32Z"/></g>
  <g stroke="#37567b" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
   <path d="M38 326 91 258 116 248 128 220 271 218 292 224 307 269 324 281 351 336" stroke="none" fill="#769edf"/>
   <path d="M51 321l49-61 41-18 4-13h118l31 9-36 56-32 13-5 25H50" fill="#acd0f9" stroke="none"/>
   <path d="M105 316l31-23 13-34 67-2 15 9-41 9-10 32-31 23" fill="url(#lines)" stroke="none"/>
   <path d="M251 226l45 11 10 33 18 12 24 49M267 238l-20 33-19 15-9 26M277 290l-7 24-6 5M147 242l-9 16-21 8" fill="none"/>
   <path d="M51 306l16-23 24-8 8-31 18-9 6-14 24-6 38 4 47-3 50 1 12 10v7l-12 5-20-3-14 6-62-1-8-4-35 6-8-5-27 7-7 25-9 13-17 4-14 19Z" fill="#daeaff"/>
   <path d="M138 223l-5-8 9-6 14 3 3 10M98 273l9-16 16 3 3 7-13 6Z" fill="#b0cff6"/>
   <path d="M177 258l6-6m0 7 6-7m0 7 6-7M296 285l8-3m-12 8 11-3M105 306l8-10m-1 11 8-11" stroke="#5478aa" stroke-width="1.3"/>
  </g>
  <path d="M44 324Q148 302 265 326" stroke="#628dd0" stroke-width="2" fill="#8eb2e6"/>
  ${[ [112,134,6],[411,43,5],[715,75,7],[459,194,5,'#fff'],[75,199,5,'#fff'],[594,210,4,'#fff'] ].map(p=>twinkle(...p)).join('')}
  <path d="M306 87Q499 87 692 258" fill="none" stroke="${ink}" stroke-width="2.3" stroke-linecap="round" stroke-dasharray="7 8"/>
  <g fill="#ffb77c" stroke="#ab624a" stroke-width="1.6">${[.23,.46,.69,.92].map((u,i)=>`<circle cx="${306+386*u}" cy="${87+171*u*u}" r="${5+i*.9}" opacity="${.65+i*.06}"/>`).join('')}</g>
  <g stroke-width="2.3" stroke="${ink}" fill="none" stroke-linecap="round" stroke-linejoin="round"><path d="M308 61h75l-11-6m11 6-11 6M667 116l-1 51-6-11m6 11 7-10"/></g>
  <g fill="${ink}" font-family="Georgia,'Times New Roman',serif" font-size="25" font-style="italic" font-weight="bold"><text x="334" y="51">v₀</text><text x="680" y="146">g</text></g>
  ${explorer()}
  <ellipse id="ball-shadow" cx="690" cy="272" rx="15" ry="2.8" fill="#38659c" opacity=".36"/>
  ${ballSVG(306,87,15,-10,.94)}
  <g id="flyball" transform="translate(499 129.75)">${ballSVG(0,0,16)}</g>
 </svg>`;
}
const spots=[
 // 行星环
 `<g transform="rotate(-28 64 52)">
 <ellipse cx="64" cy="52" rx="55" ry="14" stroke-width="2" stroke-dasharray="4 5" fill="none"/>
 <circle cx="62" cy="51" r="32" fill="#5498f4"/><path d="M31 50Q45 65 60 68Q80 74 93 52Q88 82 63 82Q34 81 31 50" fill="#3972d3" stroke="none"/>
 <path d="M40 37Q48 26 63 26" fill="none" stroke="#b0d9ff" stroke-width="5"/>
 <path d="M35 59Q51 53 68 53Q83 54 93 49M39 66Q53 64 69 64" stroke="#254a8e" opacity=".46" fill="none" stroke-width="2"/>
 <path d="M33 42Q5 43 4 53Q3 69 64 70Q124 70 123 53Q122 44 92 42L94 48Q109 50 109 53Q101 59 62 59Q24 59 18 53Q17 51 31 48Z" fill="#ffe4a3"/>
 <ellipse cx="44" cy="47" rx="5.8" ry="3" stroke="none" fill="#b9dfff"/><circle cx="81" cy="33" r="3" stroke="none" fill="#2f68c6"/>
 </g><circle cx="105" cy="69" r="6.3" fill="#ffb23e"/>${twinkle(16,31,5)}${twinkle(102,14,5)}${twinkle(40,89,3)}`,
 // 磁铁
 `<path d="M24 41C12 11 56-5 79 19M32 49C10 10 98-9 104 26M45 23Q35 28 39 40" stroke="#a45436" stroke-dasharray="3 4" stroke-width="1.7" fill="none"/>
 <g transform="rotate(37 62 52)">
 <path d="M29 18l8-5h21v40q10 12 19-1V10h20l6 7v40c-1 47-72 49-74-1Z" fill="#cc4435"/>
 <path d="M38 13h20v43q0 7 11 7l-9 11-18-7Z" fill="#bb4733"/>
 <path d="M28 18h22v39c0 17 24 17 24 0V18h22v38c0 46-68 46-68 0Z" fill="#fa5a42"/>
 <path d="M28 18l8-6h22l-8 6v16H28Zm46 0 7-6h22l-7 6v16H74Z" fill="#faf6e9"/>
 <path d="M28 18h22m24 0h22l7-6v17l-7 5M50 34l8-5V12" fill="#94b5db" stroke-width="1.7"/>
 <path d="M34 42v15c0 12 8 22 18 24" fill="none" stroke="#ffc5a9" stroke-width="4"/>
 <path d="M80 41v12" stroke="#ffd0ab" stroke-width="4"/>
 </g><path d="M86 5l-17 16 9 2-7 15 21-20-10-1Z" fill="#ffd35f" stroke-width="2"/>
 ${twinkle(23,74,5)}${twinkle(115,56,4)}`,
 // 棱镜
 `<path d="M5 32L45 51" stroke="#ffffff" stroke-width="9"/><path d="M3 29L46 49M2 35l40 19" fill="none" stroke-width="1.8"/>
 <path d="M16 80L58 12 78 19 111 74 90 86Z" fill="#daf8fc"/><path d="M58 12L90 86 111 74 78 19Z" fill="#82d8df"/>
 <path d="M16 80L77 69l14 17Z" fill="#9bdfec"/><path d="M29 70l26-40" fill="none" stroke="white" stroke-width="4"/>
 ${['#f4674e','#ffae43','#ffda49','#64c887','#539aea','#9866e4'].map((c,i)=>`<path d="M36 48L${73+i*1.6} ${42+i*2.8}L123 ${25+i*7.7}" stroke="${c}" stroke-width="${3.5+i*.18}" fill="none"/>`).join('')}
 <path d="M87 78l-24-54m-36 45 8-14" fill="none" stroke-width="1.7"/>
 ${twinkle(19,59,4)}${twinkle(98,16,4)}${twinkle(93,91,3)}`,
 // 温度计和太阳
 `<g stroke-width="2.2" transform="translate(83 37)rotate(10)"><circle r="20" fill="#ffbb3c"/>${Array.from({length:12},(_,i)=>`<path d="M0-26v-6" transform="rotate(${i*30})"/>`).join('')}<path d="M-12-4q0-6 8-8" stroke="#fff1aa" stroke-width="4" fill="none"/></g>
 <g transform="rotate(24 52 50)"><path d="M39 64V18A12 12 0 0 1 63 18V64A19 19 0 1 1 39 64Z" fill="#fff9ef"/><path d="M55 16v51a12 12 0 1 1-8 0V16Z" fill="#dae8f3" stroke="none"/>
 <path d="M55 34v34a12 12 0 1 1-8 0V34Z" fill="#ff653b" stroke="none"/><circle cx="48" cy="75" r="3.5" stroke="none" fill="#ffdf99"/>
 <path d="M57 19h6m-5 9h5m-5 9h5m-5 9h5m-5 9h5" stroke-width="2"/></g>
 <path d="M18 25c-9 9 9 13 0 22M29 21c-9 9 9 13 0 22" stroke="#ea7126" stroke-width="3" fill="none"/>
 ${twinkle(94,77,5)}${twinkle(20,61,3)}`,
 // 原子
 `<g transform="translate(63 51)rotate(-14)">
 <ellipse rx="46" ry="17" fill="#ccbbff" fill-opacity=".7" transform="rotate(2)"/><ellipse rx="46" ry="17" fill="#cab6ff" fill-opacity=".22" transform="rotate(62)"/><ellipse rx="46" ry="17" fill="#cab6ff" fill-opacity=".24" transform="rotate(-58)"/>
 <circle r="13" fill="#9c75eb"/><circle cx="-3.5" cy="-4.5" r="3.8" stroke="none" fill="#ecd9ff"/>
 <circle cx="-40" cy="-10" r="7" fill="#ff8d47"/><circle cx="29" cy="-31" r="6.2" fill="#ffbf49"/><circle cx="30" cy="29" r="6.3" fill="#8262dc"/>
 </g>${twinkle(107,26,5)}${twinkle(27,77,5)}${twinkle(20,20,3)}`,
 // 烧瓶
 `<g transform="rotate(13 60 50)">
 <path d="M46 16h31L75 42l26 34q6 14-10 14H27q-13-1-8-14l28-34Z" fill="#fffefa"/><path d="M49 19H73v8H49" fill="#b8dbd8" stroke="none"/>
 <path d="M37 57q9-7 23-2t26 0l15 22q4 13-10 13H27q-13-1-8-14Z" fill="#66d5af"/>
 <path d="M20 76Q35 60 56 69t43 6l1 7q-1 7-9 7H28q-13-1-8-13Z" fill="#36b796" stroke="none"/>
 <rect x="39" y="9" width="44" height="11" rx="5" fill="#d3f6f1"/>
 <path d="M51 31h9m-9 10h6M31 76l9-13" fill="none" stroke="white" stroke-width="3.5"/>
 <circle cx="65" cy="47" r="4" fill="#85e5ca" stroke-width="1.4"/><circle cx="58" cy="73" r="5" fill="#bdffe1" stroke-width="1.5"/><circle cx="75" cy="62" r="3" fill="#eafff5" stroke-width="1.5"/></g>
 <circle cx="97" cy="25" r="5" fill="#79d8bc" stroke-width="1.8"/><circle cx="27" cy="37" r="4" fill="#7aebc5" stroke-width="1.8"/>
 ${twinkle(107,52,5)}${twinkle(34,18,4)}`
];
function spot(i){return `<svg viewBox="0 0 126 102" class="spot" aria-hidden="true" stroke="${ink}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" fill="none">${spots[i%6]}</svg>`}
function graphCard(id){
 if(typeof subject!=='undefined'&&subject==='chem')return cExamChart(id);
 if(typeof subject!=='undefined'&&subject==='math')return mathQuestionPlot(id);
 const charts={
 'graph-4':[[0,8,20],[0,10,20],[[0,20],[8,20],[20,0]],'时间 / s','速度 / (m/s)'],
 'battery-4':[[0,.2,.4,.6,.8],[1.1,1.2,1.3,1.4,1.5],[[0,1.5],[.2,1.4],[.4,1.3],[.6,1.2],[.8,1.1]],'电流 / A','电压 / V'],
 'faraday-4':[[0,1,2,3],[0,.01,.02],[[0,0],[1,.02],[2,.02],[3,0]],'时间 / s','磁通量 / Wb'],
 'photo-4':[[5,6,7,8,9],[0,.41,.82,1.23,1.64],[[5,0],[7,.82],[9,1.64]],'频率 / (10¹⁴ Hz)','遏止电压 / V']
 };
 if(id==='tape-4'||id==='power-4'){
 const rows=id==='tape-4'?[['计数点','A','B','C','D','E'],['位置 / cm','0','2','6','12','20']]:[['电压 / V','0','10','18','20','22'],['电流 / A','4.2','4','3','2','0']];
 return `<div class="tablewrap"><table>${rows.map(r=>`<tr><th>${r[0]}</th>${r.slice(1).map(z=>`<td>${z}</td>`).join('')}</tr>`).join('')}</table></div>`
 }
 if(!charts[id])return '';
 let [xs,ys,p,xn,yn]=charts[id],X=n=>65+(n-xs[0])/(xs.at(-1)-xs[0])*288,Y=n=>176-(n-ys[0])/(ys.at(-1)-ys[0])*132;
 return `<svg viewBox="0 0 440 232" role="img" aria-label="${xn} 与 ${yn}。数据 ${p.map(a=>a.join('，')).join('。')}" class="qchart" fill="${ink}" font-size="14"><text x="28" y="20">${yn}</text><text x="402" y="221" text-anchor="end">${xn}</text>
 ${xs.map(x=>`<path d="M${X(x)} 44V176" stroke="#c0cde3" stroke-dasharray="4 4"/><text x="${X(x)}" y="197" text-anchor="middle">${x}</text>`).join('')}
 ${ys.map(y=>`<path d="M65 ${Y(y)}H355" stroke="#c0cde3" stroke-dasharray="4 4"/><text x="53" y="${Y(y)+5}" text-anchor="end">${y}</text>`).join('')}
 <path stroke="${ink}" stroke-width="1.5" fill="none" d="M61 37l4-7 4 7M65 30v146h329l-7-4m7 4-7 4"/>
 <polyline points="${p.map(([x,y])=>[X(x),Y(y)].join(',')).join(' ')}" fill="none" stroke="#326fce" stroke-width="3"/>
 ${p.map(([x,y])=>`<circle cx="${X(x)}" cy="${Y(y)}" r="4" fill="${orange}"/>`).join('')}</svg>`
}

// 每个模型根据同一组参数计算几何位置和读数。u 是本次演示中的相对时刻。
let labs={};
const radians=d=>d*Math.PI/180, pi=Math.PI, tau=2*pi, sn=Math.sin, cs=Math.cos;
const navy='#1e3859', sea='#158675', fire='#f36c31', ice='#4488de';
const num=(n,k=2)=>Number(n.toFixed(k)).toString();
const pathD=(d,s=navy,w=2,f='none',dash='')=>`<path d="${d}" stroke="${s}" stroke-width="${w}" fill="${f}" stroke-linejoin="round" stroke-linecap="round" ${dash?'stroke-dasharray="'+dash+'"':''}/>`;
const line=(x,y,X,Y,s=navy,w=2,d='')=>pathD(`M${x} ${y}L${X} ${Y}`,s,w,'none',d);
const dot=(x,y,r=6,f=fire,s=navy,w=1.8)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${f}" stroke="${s}" stroke-width="${w}"/>`;
const rect=(x,y,w,h,f='white',s=navy,r=5,sw=2)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${f}" stroke="${s}" rx="${r}" stroke-width="${sw}"/>`;
const txt=(x,y,str,c=navy,size=16,anchor='middle')=>`<text x="${x}" y="${y}" text-anchor="${anchor}" font-size="${size}" font-weight="600" fill="${c}">${str}</text>`;
function arr(x,y,X,Y,c=navy,w=2.6){
 const a=Math.atan2(Y-y,X-x),k=Math.min(10,Math.hypot(Y-y,X-x)*.45);
 if(k<.45)return '';
 return line(x,y,X,Y,c,w)+pathD(`M${X-k*cs(a-.48)} ${Y-k*sn(a-.48)}L${X} ${Y}L${X-k*cs(a+.48)} ${Y-k*sn(a+.48)}`,c,w)
}
const seq=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('');
const curveD=(f,n=60)=>seq(n+1,i=>(i?'L':'M')+f(i/n).map(z=>Number(z.toFixed(3))).join(' '));
function springD(x,y,l){return pathD(`M${x} ${y}h12`+seq(17,i=>`L${x+12+(l-24)*(i+1)/18} ${y+(i%2?-10:10)}`)+`L${x+l-12} ${y}h12`,navy,2.8)}
function cart(x,y,color=ice){
 return rect(x-27,y-16,54,25,color,navy,6)+line(x-16,y-8,x-5,y-8,'white',3)+dot(x-16,y+11,6,navy)+dot(x+16,y+11,6,navy)+dot(x-16,y+11,2,'white','none')+dot(x+16,y+11,2,'white','none')
}
function coil(x,y,l,col=ice){
 return pathD(`M${x} ${y}`+seq(5,()=>`a${l/10} 11 0 0 1 ${l/5} 0`),col,3)
}
function plot(x,y,w,h,f,u,xlab,ylab,lo=0,hi=1,c=ice){
 let sx=v=>x+w*v,sy=v=>y+h*(hi-v)/(hi-lo),py=sy(Math.max(lo,0));
 return seq(5,i=>line(x,y+i*h/4,x+w,y+i*h/4,'#c5d6ea',1,'3 5'))+arr(x,py,x+w+14,py,navy,1.6)+arr(x,y+h+3,x,y-12,navy,1.6)+txt(x-1,y-19,ylab,navy,14,'start')+txt(x+w+12,py+20,xlab,navy,14)+pathD(curveD(v=>[sx(v),sy(f(v))],96),c,3)+line(sx(u),py,sx(u),sy(f(u)),fire,1.6,'4 4')+dot(sx(u),sy(f(u)),5,fire,'white',1.5)
}
function simDef(id,name,area,lesson,prompt,test,answer,params,run){
 labs[id]={id,name,area,lesson,prompt,test,answer,params,run,defaults:params.map(v=>v[5])}
}
const frame=(svg,values,seconds,clock='s')=>({svg,values,seconds,clock});
const speedParam=['初速度','m/s',0,12,1,4],massParam=['质量','kg',1,6,.5,2],angleParam=['夹角','°',0,180,5,60];
simDef('throw','平抛与自由落体',0,'flat','比较橙色平抛球与蓝色自由落体球，忽略阻力，取 g = 10 m/s²。','将水平初速度加倍，哪一球先落地？','两球仍同时落地。竖直运动只受重力影响，水平初速度加倍会使射程加倍。',[['初速度','m/s',0,18,1,10],['释放高度','m',2,18,1,10]],([v,h],u)=>{
 const T=Math.sqrt(h/5),t=T*u,scale=Math.min(200/h,410/Math.max(1,v*T)),x=108+v*t*scale,y=249-h*scale+5*t*t*scale,y0=249-h*scale;
 const p=z=>[108+v*z*T*scale,y0+h*z*z*scale];
 return frame(rect(27,249,564,9,'#d1e3fb',navy,3)+line(108,y0,108,248,ice,2,'5 5')+line(48,y0,48,248,navy,1)+line(42,y0,54,y0)+line(42,248,54,248)+txt(57,(y0+249)/2,h+' m',navy,15,'start')+
 pathD(curveD(p),fire,2.2,'none','5 6')+seq(9,i=>dot(...p(i/8),3.6,'#fcb07b','none'))+line(108,y,x,y,'#82a9d2',1.5,'5 6')+
 dot(108,y,10,ice)+ballSVG(x,y,11,t*62)+arr(x+3,y,x+3+v*3,y,fire)+arr(x,y+3,x,Math.min(269,y+3+30*t),ice)+
 txt(303,26,'●  平抛',fire,16)+txt(447,26,'●  自由落体',ice,16)+txt(308,282,`同一时刻 · 下落高度 ${num(5*t*t)} m`,navy,16),
 [['水平位移',num(v*t)+' m'],['竖直速度',num(10*t)+' m/s'],['落地时间',num(T)+' s'],['水平射程',num(v*T)+' m']],T)
});
simDef('motion','直线运动与图像',0,'graph','小车在直轨上保持恒定加速度。对照车的位置、x–t 曲线和 v–t 直线。','将加速度设为负值，让速度穿过零。小车何时掉头？','v–t 图穿过时间轴时速度换向，同时 x–t 图出现极值，切线水平。',[speedParam,['加速度','m/s²',-4,4,.5,1.5]],([v,a],u)=>{
 const T=6,t=T*u,x=z=>v*T*z+.5*a*(T*z)**2,s=z=>v+a*T*z,mid=a?Math.min(1,Math.max(0,-v/a/T)):0,
 min=Math.min(x(0),x(1),x(mid)),max=Math.max(x(0),x(1),x(mid),min+1),X=z=>54+506*(x(z)-min)/(max-min);
 return frame(plot(63,53,198,112,x,u,'t','x / m',min,max)+plot(363,53,198,112,s,u,'t','v / (m/s)',Math.min(0,s(1)),Math.max(s(0),s(1),1),sea)+line(20,250,592,250)+seq(7,i=>dot(X(i/6),257,2.7,ice,'none'))+cart(X(u),233)+arr(X(u),205,X(u)+Math.sign(s(u))*Math.min(Math.abs(s(u))*6,44),205,fire)+txt(308,281,'下方圆点表示每隔 1 s 的位置',navy,15),
 [['位移',num(x(u))+' m'],['速度',num(s(u))+' m/s'],['加速度',a+' m/s²']],T)
});
simDef('shot','斜抛与最佳射程',0,'oblique','地面起抛，忽略空气阻力，取 g = 10 m/s²。灰线是同速以 45° 抛出的轨迹。','依次试试 30° 和 60°，落点与最高点如何变化？','同高起落时，互余角的射程相等。60° 的竖直初速度更大，最高点更高、飞行时间更长。',[['出射速率','m/s',5,25,1,18],['仰角','°',10,80,5,40]],([v,a],u)=>{
 let vx=v*cs(radians(a)),vy=v*sn(radians(a)),T=vy/5,t=T*u,r=v*v/10,k=Math.min(492/r,408/r),p=(z,A)=>[92+k*r*sn(2*radians(A))*z,251-2*k*r*(sn(radians(A))**2)*z*(1-z)], [x,y]=p(u,a);
 return frame(line(30,252,590,252)+pathD(curveD(z=>p(z,45)),'#a9b9cf',2,'none','6 6')+pathD(curveD(z=>p(z,a)),ice,2.5)+seq(11,i=>dot(...p(i/10,a),3,ice,'none'))+ballSVG(x,y,11,280*u)+arr(x,y,x+vx*2.4,y-(vy-10*t)*2.4,fire)+txt(100,32,'θ = '+a+'°',fire,18)+txt(417,275,'虚线 · 同速 45° 轨迹','#59728e',15),
 [['水平速度',num(vx)+' m/s'],['竖直速度',num(vy-10*t)+' m/s'],['最大高度',num(vy**2/20)+' m'],['射程',num(vx*T)+' m']],T)
});
simDef('vector','两个力的合成',0,'vector','拖动夹角，沿虚线补全平行四边形。动画把第二个力平移到第一个力的末端。','两力等大，夹角接近 180° 时，合力怎样变化？','同向合力最大，反向合力最小。两力等大且反向时合力为零，零矢量没有方向。',[['力 F₁','N',1,10,1,7],['力 F₂','N',1,10,1,5],angleParam],([f,g,a],u)=>{
 const b=radians(a),X=217,Y=235,k=17,x1=k*f,y2=-k*g*sn(b),x2=k*g*cs(b),z=(1-cs(u*tau))/2;
 return frame(line(X+x2,Y+y2,X+x1+x2,Y+y2,'#8098b2',1.8,'5 5')+line(X+x1,Y,X+x1+x2,Y+y2,'#8098b2',1.8,'5 5')+arr(X,Y,X+x1,Y,ice,4)+arr(X,Y,X+x2,Y+y2,sea,4)+arr(X+z*x1,Y,X+x2+z*x1,Y+y2,sea,2.4)+arr(X,Y,X+x1+x2,Y+y2,fire,4)+dot(X,Y,5,navy)+txt(107,33,'F₁ = '+f+' N',ice)+txt(250,33,'F₂ = '+g+' N',sea)+txt(460,33,'对角线 · 合力',fire)+txt(304,272,'夹角 '+a+'°'),
 [['合力大小',num(Math.hypot(x1+x2,y2)/k)+' N'],['水平分量',num((x1+x2)/k)+' N'],['竖直分量',num(-y2/k)+' N']],4)
});
simDef('force','力、摩擦与加速度',0,'friction','在水平面上用水平力推静止的物块。g 近似取 10 m/s²。为方便比较，这里把最大静摩擦力简化为与滑动摩擦力相等。','逐渐增大推力，什么时候物块才会加速？','竖直方向只有支持力和重力，故 N=mg。未滑动时，静摩擦恰好抵消推力；超过上限后，滑动摩擦力为 μN，剩下的合力使物块加速。',[['水平推力','N',0,32,1,14],massParam,['摩擦因数','',0,.8,.05,.3]],([F,m,k],u)=>{
 let f=Math.min(F,10*m*k),a=(F-f)/m,T=a?Math.sqrt(12/a):3,t=T*u,x=168+(a?258*u*u:0);
 return frame(rect(24,222,571,14,'#b5ccea',navy,1)+seq(39,i=>line(29+14.4*i,235,24+14.4*i,243,navy,1))+rect(x-42,167,84,55,'#ffbc72',navy,6)+txt(x,200,m+' kg')+
 arr(x+1,143,x+1+F*4,143,fire,4)+txt(x+F*2,132,'推力 '+F+' N',fire)+arr(x-2,211,x-2-f*4,211,sea,3)+txt(x-f*2,265,'摩擦 '+num(f)+' N',sea)+txt(308,55,a?'滑动 · 加速前进':'静止 · 水平合力为零',navy,20),
 [['合力',num(F-f)+' N'],['加速度',num(a)+' m/s²'],['速度',num(a*t)+' m/s'],['位移',num(.5*a*t*t)+' m']],T)
});
simDef('lift','电梯里的体重秤',0,'lift','人随轿厢竖直匀变速运动，只受重力和秤的支持力。向上为正，g 近似取 10 m/s²。','让电梯向下运动但加速度向上，比较支持力和重力。','秤读到的压力大小等于支持力 N。由 N−mg=ma，向下减速时 a>0，读数大于静止时；a=−g 时 N=0，重力仍在。',[['初速度','m/s',-8,8,1,-6],['加速度','m/s²',-10,6,1,2],['人的质量','kg',40,80,5,55]],([v,a,m],u)=>{
 let t=u*2,y=190-(v*t+.5*a*t*t)*1.8,N=m*(10+a),z=y-51;
 return frame(line(75,10,75,281,'#b5c9e5',4)+line(255,10,255,281,'#b5c9e5',4)+rect(88,y-118,155,123,'#f4f9ff')+rect(123,y-12,84,11,'#9ac8df')+helmet(132,y-102,.63)+rect(144,y-49,42,34,'#ff9c58')+
 arr(276,z,276,z-(10+a)*4,ice,4)+arr(304,z,304,z+40,fire,4)+txt(282,37,'N',ice)+txt(329,245,'G',fire)+txt(466,98,'秤的读数')+txt(466,147,num(N)+' N',navy,33)+txt(466,190,N===0?'完全失重':a<0?'失重':a>0?'超重':'平衡',sea,20),
 [['重力',10*m+' N'],['视重',num(N)+' N'],['当前速度',num(v+a*t)+' m/s']],2)
});
simDef('circle','圆周运动的两个方向',0,'centripetal','这里做匀速圆周运动，速率不变，只有速度方向在变。橙色是切向速度，蓝色是指向圆心的加速度。箭长各自按比例缩放。','半径加倍，保持角速度不变，线速度和加速度怎样变化？','两者都加倍。v = ωr，a = ω²r。若保持线速度不变，则 a = v²/r，会减半。',[['轨道半径','m',.5,3,.25,2],['角速度','rad/s',.5,4,.5,2]],([r,w],u)=>{
 let t=tau*u,X=245,Y=144,R=31*r,x=X+R*cs(t),y=Y-R*sn(t),b=10+4*r*w,j=Math.min(.95,w*w/15+.06);
 return frame(dot(X,Y,R,'#e3eeff','#87a9d6',1.6)+line(X,Y,x,y,navy,1.6,'5 4')+dot(X,Y,4,navy)+arr(x,y,x-b*sn(t),y-b*cs(t),fire,3.6)+arr(x,y,x-(x-X)*j,y-(y-Y)*j,ice,3.6)+dot(x,y,9,'#ffbc4c')+txt(458,98,'切向速度 v',fire,18)+txt(457,142,'向心加速度 a',ice,18)+txt(457,185,'相互垂直',navy,15),
 [['线速度',num(r*w)+' m/s'],['向心加速度',num(r*w*w)+' m/s²'],['周期',num(tau/w)+' s']],tau/w)
});
simDef('orbit','地球卫星的轨道',0,'orbit','蓝色为固定的近地圆轨道，橙色为可调的圆轨道。取地球半径 6400 km，表面重力加速度 9.8 m/s²。','哪颗卫星更快转完一圈？改变轨道半径，观察周期。','同一中心天体下 T² 正比于 r³。高轨道圆周速率较小，同时路程更长，所以周期更大。',[['轨道半径','倍地球半径',1.4,7,.1,2.5]],([r],u)=>{
 let T=tau*Math.sqrt((6400000/9.8)*r**3)/60,th=tau*u,ph=th*r**1.5,R=121/r;
 function sat(x,y,b,c){return `<g transform="translate(${x} ${y}) rotate(${-b*180/pi})">${rect(-16,-4,32,8,c,navy,1,1.2)+rect(-5,-7,10,14,'#fff',navy,2,1.2)}</g>`}
 return frame(dot(204,145,121,'none',fire,1.8)+dot(204,145,R,'none',ice,1.8)+dot(204,145,.81*R,'#82b6fc',navy)+
 `<g transform="translate(204 145)scale(${R*.81/35})">${pathD('M-31-9Q-22-31-10-29L-3-17 10-12 5 0-11 2-14 21-21 8-19-2Z M21-20L31-7 30 11 14 22 15 6 8-4Z','#68b9a6',2,'#68b9a6')}</g>`+
 sat(204+121*cs(th),145-121*sn(th),th,fire)+sat(204+R*cs(ph),145-R*sn(ph),ph,ice)+txt(463,83,'轨道半径',navy)+txt(463,120,r+' R',fire,26)+txt(459,172,'● 近地参考轨道',ice,16)+txt(460,207,'● 可调卫星轨道',fire,16)+txt(465,255,'示意图 · 时间加速','#7385a0',13),
 [['速率',num(Math.sqrt(9.8*6400000/r)/1000)+' km/s'],['周期',num(T,1)+' min'],['引力加速度',num(9.8/r**2)+' m/s²']],T,'min')
});
simDef('energy','滑道上的能量转化',0,'energy','小车从固定的光滑直斜面顶端静止滑下。以底端为零势能面，忽略转动和空气阻力，g 近似取 10 m/s²。','相同高度，增加小车质量会怎样影响到达底端的速度？','支持力与运动方向垂直，不做功。下降高度 h 损失的重力势能全部变成动能：mgh=½mv²。两边约去质量 m，末速率就只与高度和重力加速度有关。',[['起点高度','m',1,10,.5,6],massParam],([h,m],u)=>{
 let H=h*17,k=u*u,theta=Math.atan(H/315),E=m*10*h,T=Math.sqrt(2*((315/17)**2+h*h)/10/h),x=55+k*315,y=237-H+k*H;
 return frame(pathD(`M55 ${237-H}L370 237H55Z`,navy,2,'#cee2f7')+line(31,238,402,238)+`<g transform="translate(${x} ${y})rotate(${theta*180/pi})">${cart(0,-17,fire)}</g>`+
 txt(120,267,'当前位置高度 '+num(h*(1-k))+' m')+[1-k,k,1].map((z,i)=>rect(419+60*i,62,33,166,'white','#bdcde2',4,1)+rect(419+i*60,228-166*z,33,166*z,[ice,fire,sea][i],'none',4)+txt(436+60*i,254,['势能','动能','总能'][i],navy,15)).join(''),
 [['重力势能',num(E*(1-k))+' J'],['动能',num(E*k)+' J'],['机械能',E+' J'],['速率',num(Math.sqrt(20*h*k))+' m/s']],T)
});
simDef('collision','小车碰撞与动量',0,'collision','光滑水平面，甲车以 4 m/s 向右正碰静止的乙车。e 表示恢复系数，0 为粘连，1 为弹性。','让两车等质量，比较 e 为 1 和 0 时的碰后速度。','完全弹性时等质量小车交换速度，粘连时两车共速 2 m/s。两种情况下总动量都相同，粘连时动能减少。',[['甲车质量','kg',1,5,.5,2],['乙车质量','kg',1,5,.5,3],['恢复系数 e','',0,1,.1,1]],([m,n,e],u)=>{
 let b=4*(1+e)*m/(m+n),a=4-(n/m)*b,post=u>=.5,t=u*2-1,x=245+39*t*(post?a:4),y=299+39*Math.max(t,0)*b,v=post?a:4,w=post?b:0;
 return frame(line(24,184,591,184)+line(271,53,271,218,'#8ba7ba',1.5,'6 6')+cart(x,167,fire)+cart(y,167,ice)+txt(x,142,'甲',fire,15)+txt(y,142,'乙',ice,15)+arr(x,110,x+12*v,110,fire)+arr(y,93,y+12*w,93,ice)+txt(306,35,post?'碰后 · '+(e===0?'粘连':e===1?'弹性碰撞':'非弹性碰撞'):'碰前 · 甲车向右，乙车静止')+txt(308,258,`总动量 ${num(m*v+n*w)} kg·m/s`,sea,18),
 [['甲车速度',num(v)+' m/s'],['乙车速度',num(w)+' m/s'],['总动能',num(.5*(m*v*v+n*w*w))+' J'],['损失动能',num(8*m-.5*(m*v*v+n*w*w))+' J']],2)
});
simDef('spring','水平弹簧振子',2,'restore','忽略摩擦和弹簧质量，振幅 0.20 m，始终在线性范围内。虚线处为原长，向右为正。蓝箭头和读数表示带方向的力 Fₓ=−kx，大小为 k|x|。','把进度拖到两端和中点，比较位移、回复力的正负。什么时候速率最大？','拉长时 x>0，弹簧向左拉；压短时 x<0，向右推。过平衡点时形变量为零，弹性势能最低。无能量损耗，所以此时动能最大，速率最大。',[massParam,['劲度系数','N/m',10,100,5,50]],([m,k],u)=>{
 let T=tau*Math.sqrt(m/k),a=tau*u,s=.2*cs(a),v=-.2*tau/T*sn(a),x=293+685*s;
 return frame(rect(45,42,12,91,navy)+line(40,132,564,132)+line(293,22,293,150,'#7995bc',1.5,'4 4')+springD(56,108,x-83)+rect(x-27,86,54,45,'#ffbc72')+txt(x,114,m+' kg')+arr(x,65,x-6*k*s,65,ice,3.5)+txt(x,50,'F',ice,16)+plot(55,188,474,78,z=>cs(tau*z),u,'t','位移',-1,1),
 [['位移',num(s,3)+' m'],['回复力',num(-k*s)+' N'],['速度',num(v)+' m/s'],['周期',num(T)+' s']],T)
});
simDef('pend','单摆与重力',2,'pendulum','摆角较小，忽略空气阻力。取初始摆角 9°，以简谐近似计算摆动。','把摆长增为四倍，周期增为多少倍？若搬到月球呢？','周期 T = 2π√(L/g)。摆长变为四倍，周期变为两倍。月球表面 g 较小，相同长度的摆会更慢。',[['摆长','m',.2,2,.1,1],['重力加速度','m/s²',1.6,12,.1,9.8]],([l,g],u)=>{
 let a=radians(9)*cs(tau*u),R=110*l,T=tau*Math.sqrt(l/g),X=z=>180+R*sn(z),Y=z=>33+R*cs(z);
 return frame(rect(96,22,168,11,navy)+line(180,33,180,260,'#90aacf',1.3,'4 6')+pathD(curveD(v=>[X(radians(18*v-9)),Y(radians(18*v-9))]),'#a2b4cd',2)+line(180,33,X(a),Y(a))+dot(180,33,4,'white')+dot(X(a),Y(a),11,'#ff9855')+txt(92,145,l+' m')+
 plot(330,78,210,155,z=>9*cs(tau*z),u,'t','摆角 / °',-9,9)+txt(435,268,'一个周期',navy,15),
 [['当前摆角',num(a*180/pi,1)+'°'],['周期',num(T,3)+' s'],['频率',num(1/T,3)+' Hz']],T)
});
simDef('wave','横波与质点振动',2,'wave','波形向右移动，橙色质点固定在 x = 4 m 处，仅上下振动。下图记录它的位移。','保持波速不变，将频率加倍。相邻波峰的距离怎样变化？','波长 λ = v/f，因此频率加倍、波长减半。波越过质点，质点没有随波水平迁移。',[['波速','m/s',2,8,.5,4],['频率','Hz',.5,2.5,.25,1]],([v,f],u)=>{
 const l=v/f,T=2/f,F=(x,z)=>sn(tau*(x/l-2*z)),y=84-37*F(4,u);
 return frame(line(30,84,583,84,'#93b0d1',1.4)+pathD(curveD(z=>[34+544*z,84-37*F(8*z,u)],230),ice,2.5)+seq(33,i=>dot(34+17*i,84-37*F(i/4,u),3.8,ice,'#184674',.8))+line(306,37,306,134,navy,1.1,'4 4')+dot(306,y,7,fire)+arr(432,25,566,25,sea)+txt(380,30,'波速 v',sea,15)+txt(70,30,'波形图')+txt(574,110,'x')+plot(70,189,468,75,z=>F(4,z),u,'t','橙色质点的振动图',-1,1,fire),
 [['波长',num(l)+' m'],['振动周期',num(1/f)+' s'],['质点位移',num(.1*F(4,u),3)+' m']],T)
});
simDef('light','光的折射与全反射',2,'refraction','从上方介质入射，所有角度都从法线量起。光线移动的白点只用来指示传播方向。','将上方折射率设为 1.5，下方设为 1.0，缓慢增大入射角。','从光密介质到光疏介质时，临界角约 41.8°。超过它没有传播到下方的折射光，只剩全反射。',[['入射角','°',0,85,1,42],['上方折射率','',1,2,.05,1],['下方折射率','',1,2,.05,1.5]],([a,n,m],u)=>{
 const A=radians(a),val=n*sn(A)/m,B=val>1+1e-10?null:Math.asin(Math.min(val,1)),X=298,Y=144,l=121;
 const ray=(t,dir,c,rev=false)=>{
  let x=l*sn(t),y=l*cs(t)*dir,f=rev?1-u:u;
  return line(X,Y,X+x,Y+y,c,3)+arr(X+x*(rev?.62:.38),Y+y*(rev?.62:.38),X+x*(rev?.38:.62),Y+y*(rev?.38:.62),c)+dot(X+x*f,Y+y*f,4,'white',c,1.7)
 };
 return frame(rect(8,6,592,138,n>m?'#d2e6fb':'#f6faff','none')+rect(8,144,592,138,n>m?'#f6faff':'#d2e6fb','none')+line(18,Y,592,Y,navy)+line(X,15,X,269,'#5f7b98',1.6,'5 5')+
 ray(-A,-1,fire,true)+(n!==m?ray(A,-1,ice):'')+(B===null?'':ray(B,1,sea))+dot(X,Y,3.5,navy)+txt(83,42,'入射光',fire)+txt(82,118,'n₁ = '+n)+txt(82,188,'n₂ = '+m)+txt(512,48,n===m?'同种折射率':'反射光',ice)+txt(505,214,B===null?'全反射':'折射光',sea)+txt(331,24,'法线',navy,14),
 [['入射角',a+'°'],['折射角',B===null?'全反射':num(B*180/pi,1)+'°'],['临界角',n>m?num(Math.asin(m/n)*180/pi,1)+'°':'无']],2,'演示')
});
simDef('slit','双缝干涉条纹',2,'slit','左侧为同相波源波前示意，右侧按小角度双缝公式绘出亮度。屏上纵向范围为 ±10 mm。','改变波长和缝距，怎样让条纹明显变宽？','增大波长或屏距、减小双缝间距都能使条纹变宽。相邻亮纹的间距是 Lλ/d。',[['波长','nm',400,700,10,580],['缝距','mm',.15,.6,.05,.3],['屏距','m',1,3,.25,2]],([lambda,d,L],u)=>{
 let gap=lambda*.001*L/d,color=`hsl(${Math.round(263-(lambda-400)*.875)} 96% 58%)`,s=d*104;
 return frame(rect(40,18,356,245,'#142b4b','none',10)+seq(6,i=>line(49+i*8+u*8,34,49+i*8+u*8,248,'#7fb7e0',1.5))+line(109,26,109,134-s,'#e1ebff',6)+line(109,146-s,109,134+s,'#e1ebff',6)+line(109,146+s,109,252,'#e1ebff',6)+
 `<svg x="112" y="20" width="268" height="241" overflow="hidden">${[-1,1].map(sign=>seq(20,i=>dot(0,120+sign*s,(i+u)*lambda/27,'none',color,1.5))).join('')}</svg>`+
 rect(423,19,119,243,'#172941','none',5)+seq(240,i=>`<rect x="432" y="${20+i}" width="100" height="1.17" fill="${color}" opacity="${cs(pi*(i-120)/12/gap)**2}"/>`)+txt(577,32,'+10',navy,13)+txt(573,145,'0',navy,14)+txt(577,258,'−10',navy,13)+txt(209,285,'波前示意',navy,14)+txt(483,285,'光屏 / mm',navy,14),
 [['亮纹间距',num(gap,3)+' mm'],['半间距',num(gap/2,3)+' mm'],['光的波长',lambda+' nm']],2,'演示')
});
simDef('field','点电荷与电场叠加',1,'field','两源电荷相距 2 m，P 位于其中垂线上。小箭头表示方向，彩色箭头为 P 点各场及合场。','把右边电荷设成与左边等量同号、异号，再把 P 移到中点。','等量同号时中点两场抵消。等量异号时中点两场同向，合场从正电荷指向负电荷。',[['左电荷','nC',-4,4,1,2],['右电荷','nC',-4,4,1,-2],['P 点高度','m',-.9,.9,.1,.6]],([q1,q2,h],u)=>{
 const E=(x,y,d,q)=>{let dx=x-d,k=9*q/Math.max(.001,Math.hypot(dx,y)**3);return [k*dx,k*y]};
 let a=E(0,h,-1,q1),b=E(0,h,1,q2),ex=a[0]+b[0],ey=a[1]+b[1],X=305,Y=145-104*h,K=39/Math.max(15,Math.hypot(...a),Math.hypot(...b),Math.hypot(ex,ey));
 function charge(x,q){return dot(x,145,20,q>0?fire:q<0?ice:'#a6b9ce')+txt(x,151,(q>0?'+':'')+q,'white',16)}
 return frame(seq(11,i=>seq(23,j=>{
  let x=26+25*j,y=18+i*25,aa=E((x-X)/104,(145-y)/104,-1,q1),bb=E((x-X)/104,(145-y)/104,1,q2),dx=aa[0]+bb[0],dy=-aa[1]-bb[1],m=Math.hypot(dx,dy);
  if(m<.0001)return '';
  let l=(11+3*sn(tau*u))/m;return arr(x-dx*l/2,y-dy*l/2,x+dx*l/2,y+dy*l/2,'#8daed3',1.25)
 }))+charge(201,q1)+charge(409,q2)+line(X,44,X,251,navy,1,'5 5')+
 arr(X,Y,X+a[0]*K,Y-a[1]*K,fire,2.4)+arr(X,Y,X+b[0]*K,Y-b[1]*K,ice,2.4)+arr(X,Y,X+ex*K,Y-ey*K,sea,3.6)+dot(X,Y,4,navy)+txt(X-15,Y-10,'P')+txt(511,49,'绿色 · 合场',sea,15),
 [['水平场强',num(ex)+' N/C'],['竖直场强',num(ey)+' N/C'],['合场大小',num(Math.hypot(ex,ey))+' N/C']],3,'演示')
});
simDef('plate','平行板与粒子偏转',1,'deflect','板长 0.20 m，间距 0.10 m。粒子从中心线沿水平入射，忽略重力和边缘场。','让板间电压变号，再将入射速率增大到两倍。观察粒子是否会碰板。','电压变号会使偏转反向。不碰板时，出板偏移与速率平方成反比。若先撞板，动画在碰撞处停止。',[['上板对下板电压','V',-80,80,5,35],['入射速率','km/s',5,30,1,14],['比荷 q/m','10⁶ C/kg',-2,2,.5,1]],([U,v,q],u)=>{
 let a=q*1e6*U/.1,V=v*1000,T=Math.min(.2/V,a?Math.sqrt(.1/Math.abs(a)):Infinity),hit=T<.2/V-1e-12,coords=z=>[96+V*T*z*2100,145+.5*a*(z*T)**2*2100],x=coords(u);
 const plus=U>0?'+':U<0?'−':'0',minus=U<0?'+':U>0?'−':'0';
 return frame(rect(93,22,426,18,U>0?'#ffba8c':'#b1d4fe')+rect(93,250,426,18,U>0?'#b1d4fe':'#ffba8c')+
 seq(10,i=>txt(110+43*i,36,plus)+txt(110+43*i,264,minus)+(U?arr(112+43*i,U>0?63:226,112+43*i,U>0?226:63,'#9cb9d9',1.6):''))+
 line(44,145,561,145,navy,1,'6 5')+pathD(curveD(coords),fire,2.6)+dot(...x,8,q>0?fire:q<0?ice:navy)+txt(54,126,'v₀ →')+txt(556,89,'E',navy,18),
 [['场强大小',Math.abs(U)*10+' V/m'],['当前偏移',num(.5*a*(T*u)**2*1000)+' mm'],['结果',hit?'碰到极板':'通过极板']],T*1e6,'μs')
});
simDef('circuit','闭合电路与电源功率',1,'emf','这里的电源有内阻 r，不是理想恒压电源。只接纯电阻 R，忽略导线电阻。橙点仅示意约定的电流方向。','固定电动势和内阻，让外电阻从小到大变化，输出功率在哪里达到峰值？','电流 I=ℰ/(R+r)，外电阻得到的功率 I²R=ℰ²/[4r+(R−r)²/R]。当 R=r，平方项为零，分母最小，输出功率最大。这时内、外电阻各分走一半电压。',[['电动势','V',1,12,.5,6],['内电阻 r','Ω',.5,5,.5,2],['外电阻 R','Ω',.5,15,.5,4]],([e,r,R],u)=>{
 let I=e/(R+r),U=I*R;
 function along(s){let d=(s%1)*778;if(d<217)return [62+d,56];if(d<389)return [279,56+d-217];if(d<606)return [279-(d-389),228];return [62,228-(d-606)]}
 return frame(pathD('M62 132V56H279V228H62V154',navy,2.8)+seq(12,i=>{let [x,y]=along(i/12+u);return x===62&&y>123&&y<164?'':dot(x,y,3.5,fire,'none')})+line(38,132,86,132,navy,4)+line(50,154,74,154,navy,4)+txt(32,122,'+',fire,18)+txt(33,174,'−',ice,17)+txt(111,150,e+' V')+
 rect(139,43,79,26,'#c7dcf6')+txt(178,32,`r = ${r} Ω`)+rect(262,105,34,75,'#ffc784')+arr(232,202,313,92,navy,2.1)+txt(217,138,`R ${R} Ω`)+txt(158,265,'电流方向示意',fire,14)+
 plot(365,62,194,152,z=>e**2*15*z/(r+15*z)**2,R/15,'R','输出功率 P',0,e**2/(4*r),sea)+txt(462,265,'峰值 R = '+r+' Ω',sea,15),
 [['电流',num(I)+' A'],['端电压',num(U)+' V'],['输出功率',num(U*I)+' W'],['效率',num(R/(r+R)*100,1)+'%']],3,'演示')
});
simDef('rc','电容器的充放电',1,'rc','初始电容未充电，先接 6 V 电源。经过 5 个时间常量后切换为通过同一电阻放电。','为什么放电的一瞬间电流变号，而电容电压连续？','切换后电荷从电容极板沿电阻反向流出。电容器电压由储存的电荷决定，通过有限电阻时不能瞬时突变。',[['电阻','kΩ',1,20,1,10],['电容','μF',20,400,10,100]],([r,c],u)=>{
 let tc=r*c*.001,vol=z=>z<.5?1-Math.exp(-10*z):(1-Math.exp(-5))*Math.exp(-10*(z-.5)),curr=z=>z<.5?1-vol(z):-vol(z),V=vol(u)*6;
 return frame(plot(291,48,262,72,vol,u,'t','电容电压',0,1,ice)+plot(291,179,262,77,curr,u,'t','电流',-1,1,fire)+line(422,37,422,268,'#7389ad',1.5,'5 4')+txt(118,41,u<.5?'正在充电':'正在放电',sea,18)+rect(46,63,12,155,fire)+rect(178,63,12,155,ice)+
 seq(9,i=>i/9<vol(u)?txt(78,78+16.8*i,'+',fire)+txt(159,78+16.8*i,'−',ice):'')+txt(117,255,'τ = '+num(tc,3)+' s'),
 [['电容电压',num(V)+' V'],['电流',num(curr(u)*6/r,3)+' mA'],['电荷量',num(c*V,1)+' μC']],10*tc)
});
simDef('wire','直导线周围的磁场',1,'magfield','从导线端面看，正电流朝向观察者，用点表示，负电流背离观察者，用叉表示。','把电流方向反过来，磁场箭头和磁针指向怎样变化？','右手拇指顺电流，四指给出磁场绕向。电流反向，导线右侧磁针 N 极的指向也会反转。',[['电流','A',-6,6,1,3],['探头距离','cm',1,6,.5,4]],([I,r],u)=>{
 let d=Math.sign(I),x=221,y=145,R=21*r;
 return frame((I?seq(6,i=>{let a=(.07*i+u*d)*tau,s=21*(i+1);return dot(x,y,s,'none','#9dbde3',1.4)+arr(x+s*cs(a),y-s*sn(a),x+s*cs(a)-11*d*sn(a),y-s*sn(a)-11*d*cs(a),ice,2.2)}):'')+
 dot(x,y,14,'#ffe3c0')+(I>0?dot(x,y,5,navy):I<0?pathD('M214 138l14 14m0-14-14 14'):txt(x,y+5,'0'))+
 (I?`<g transform="translate(${x+R} ${y})scale(1 ${d})">${pathD('M0 0L-7 0 0 -26 7 0Z',navy,1.5,fire)+pathD('M-7 0L0 26 7 0Z',navy,1.5,'white')}</g>`+txt(x+R,y-33*d+4,'N',fire,14):'')+txt(478,80,'右手螺旋定则',navy,19)+txt(478,139,!I?'无电流':d>0?'⊙ 向外':'⊗ 向内',fire,20)+txt(478,187,!I?'磁场为零':d>0?'磁场逆时针':'磁场顺时针',ice,17)+txt(472,235,'理想长直导线',navy,14),
 [['探头距离',r+' cm'],['磁感应强度',num(20*Math.abs(I)/r)+' μT'],['探头处方向',I>0?'向上':I<0?'向下':'无']],6,'演示')
});
simDef('magnet','洛伦兹力与粒子轨道',1,'lorentz','匀强磁场指向纸内，粒子最初向右垂直入射。青色箭头是速度，橙色箭头是洛伦兹力。图示比例随半径变化。','速度加倍后，粒子的轨道半径和周期会怎样变？','半径加倍，周期不变。改变电荷符号则偏转方向反过来。忽略重力和相对论效应。',[['速率','km/s',5,60,5,25],['磁场强度','T',.1,1,.1,.5],['比荷大小','10⁶ C/kg',1,5,.5,2],['电荷正负','',-1,1,2,1]],([v,B,q,sign],u)=>{
 const r=v/B/q,R=52+59*r/(40+r),A=tau*u,X=221,Y=144,x=X+R*sn(A),y=Y+sign*R*cs(A);
 return frame(seq(8,i=>seq(12,j=>txt(29+j*34,27+i*34,'×','#a7bbd6',16)))+dot(X,Y,R,'none','#668cb8',1.6)+line(x,y,X,Y,'#8faed5',1.6,'4 5')+arr(x,y,x+38*cs(A),y-38*sign*sn(A),sea,3.7)+arr(x,y,x-35*sn(A),y-35*sign*cs(A),fire,3.7)+
 dot(x,y,12,sign>0?'#ff995a':'#82bbff')+txt(x,y+5,sign>0?'+':'−',navy,17)+txt(507,61,'B 向纸内',navy,17)+txt(507,105,'速度 v',sea,17)+txt(507,142,'磁场力 F',fire,17)+txt(507,196,'半径 '+num(r)+' mm')+txt(507,227,'周期 '+num(tau/q/B)+' μs'),
 [['轨迹半径',num(r)+' mm'],['周期',num(tau/q/B)+' μs'],['速率',v+' km/s']],tau/q/B,'μs')
});
simDef('flux','旋转线圈与感应电动势',1,'ac','从中性面开始，转轴垂直磁场。左侧为线圈侧视图，橙色箭头表示面积法线。每匝面积 0.05 m²。','磁通量最大时电动势怎样？若转速加倍，峰值怎样改变？','磁通量达到极值时瞬时变化率为零，电动势恰好为零。电动势峰值 NBSω 与转速成正比。',[['频率','Hz',1,10,1,2],['线圈匝数','匝',5,100,5,30],['磁场强度','T',.1,1,.1,.5]],([f,N,B],u)=>{
 let a=tau*u,phi=.05*B,E=phi*N*tau*f,x=140,y=144,dx=67*sn(a),dy=67*cs(a);
 return frame(seq(7,i=>arr(31,56+29*i,245,56+29*i,'#89b4e8',2.5))+line(x-dx,y-dy,x+dx,y+dy,navy,6)+dot(x,y,6,'white')+arr(x,y,x+87*cs(a),y-87*sn(a),fire,3)+txt(138,26,'磁场 B 向右',ice)+txt(137,272,'线圈侧视图')+
 plot(307,48,251,86,z=>cs(tau*z),u,'t','每匝磁通 Φ',-1,1,ice)+plot(307,188,251,86,z=>sn(tau*z),u,'t','感应电动势 e',-1,1,fire),
 [['每匝磁通',num(1000*phi*cs(a),1)+' mWb'],['电动势',num(E*sn(a))+' V'],['峰值',num(E)+' V'],['周期',num(1/f,3)+' s']],1/f)
});
simDef('rod','导体棒切割磁感线',1,'rod','导轨宽 0.50 m，闭合回路总电阻 2 Ω。匀强磁场向纸内，棒垂直导轨向右匀速运动。忽略摩擦和自感。','让速率变为两倍，外力需要提供的功率怎样变化？','速率加倍，感应电动势 BLv 和电流都加倍，安培力 BIL 也加倍。匀速时拉力与安培力平衡，故拉力功率 Fv 变为四倍，恰好等于回路发热功率。',[['磁感应强度','T',.2,2,.1,1],['棒的速度','m/s',.5,5,.5,3]],([B,v],u)=>{
 let x=180+318*u,E=B*.5*v,I=E/2,F=B*I*.5;
 return frame(rect(72,65,x-72,166,'#d7e8fa','none')+seq(5,i=>seq(13,j=>txt(99+j*35,91+i*30,'×','#8daed0',16)))+pathD('M562 65H72V231H562',navy,3)+rect(60,119,24,61,'#ffb274')+txt(37,150,'R')+
 rect(x-7,48,14,201,'#75a8e7')+arr(x,137,x,87,sea,3.6)+txt(x+18,110,'I',sea,15)+arr(x,153,x-42-10*F,153,fire,3.2)+txt(x-43,139,'安培力',fire,15)+arr(x,31,x+61,31,ice,3)+txt(x+80,36,'v',ice)+txt(306,275,'磁场垂直纸面向里'),
 [['动生电动势',num(E,3)+' V'],['回路电流',num(I,3)+' A'],['安培力',num(F,3)+' N'],['发热功率',num(E*I,3)+' W']],1/v)
});
simDef('gas','气体分子与压强',3,'gas','密闭容器内有 0.04 mol 理想气体。粒子是微观运动示意，读数按 pV = nRT 计算。','固定温度，把体积压缩到一半。再固定体积、提高温度，压强如何变化？','温度不变时体积减半，压强加倍。体积不变时压强与热力学温度成正比。分子撞壁使容器壁承受压力。',[['气体体积','L',.5,2.5,.1,1.5],['热力学温度','K',200,600,20,300]],([V,T],u)=>{
 let W=V*113,y=58,k=8.314*.04*T,reflect=n=>1-Math.abs(1-((n%2)+2)%2);
 return frame(rect(22,y,286,168,'#f7fbff')+rect(24+W,y+2,Math.max(0,282.5-W),164,'#e2eaf4','none',0)+rect(23+W,y-8,10,184,'#779acc',navy,3)+
 seq(40,i=>{let a=i*2.39996,s=(.7+.7*(i%9)/9)*Math.sqrt(T/300)*u*760;return dot(32+(W-16)*reflect(i*.27+s*cs(a)/(W-16)),y+9+149*reflect(i*.41+s*sn(a)/149),3.7,i%4?ice:fire,'none')})+
 txt(153,35,'恒定物质的量')+txt(155,258,'V = '+V+' L')+plot(380,74,172,134,z=>k/(.5+2*z),(V-.5)/2,'V','压强 p',0,k*2,sea)+txt(460,257,'当前温度下的等温线',sea,14),
 [['压强',num(k/V,1)+' kPa'],['pV',num(k,1)+' J'],['物质的量','0.04 mol']],5,'演示')
});
simDef('photon','光电效应的阈值',4,'photo','光子撞击金属板，按单光子模型计算最大初动能。粒子数和运动速度只作趋势示意。','先让光子能量低于逸出功，再增强光照。能不能打出电子？','单个光子的能量不足时，加大光强仍不能打出电子。越过阈值后，增大光强主要提高光电流。',[['入射波长','nm',250,780,5,420],['逸出功','eV',1.5,5,.1,2.2],['光强档位','',1,5,1,3]],([l,w,n],u)=>{
 let E=1240/l,K=Math.max(0,E-w),c=`hsl(${Math.min(275,Math.max(0,260-(l-385)*.82))} 85% 48%)`;
 return frame(rect(202,50,20,188,'#93aac7')+seq(2*n,i=>{let m=(u+i*.436)%1,y=66+i*158/(2*n-1),x=42+146*m;
 return pathD(curveD(z=>[x-27+27*z,y+4*sn(z*4*pi)],26),c,2.8)+dot(x,y,4,c,'none')+(K>0?dot(234+m*(122+Math.min(K*68,200)),y+6*sn(i*17),5,ice,navy,1):'')})+txt(100,32,l<380?'紫外光示意':l>750?'红外光示意':'入射光',c,16)+txt(212,267,'金属板')+txt(438,38,K>0?'有电子逸出':E===w?'恰达阈值':'未达到阈值',K>0?sea:fire,18)+(K>0?'':txt(433,148,'光子能量 ≤ 逸出功',navy,18))+txt(447,267,'截止波长 '+num(1240/w,1)+' nm',navy,15),
 [['光子能量',num(E,3)+' eV'],['最大初动能',E<w?'无逸出':num(K,3)+' eV'],['遏止电压',E<w?'—':num(K,3)+' V']],2,'演示')
});
simDef('decay','半衰期与统计规律',4,'decay','100 个圆点代表 100 个初始母核。深色表示未衰变，曲线为理论期望。使用固定随机样本，便于反复观察。','过一个半衰期时，剩下的母核一定恰好是 50 个吗？','单个原子核的衰变具有随机性。半衰期对应大样本的统计规律，样本较少时会有波动。',[['半衰期','天',1,15,1,5],['样本编号','',1,10,1,2]],([T,n],u)=>{
 let count=0,q=2**(-u*5),seed=7981*n;
 let points=seq(100,i=>{seed=Math.imul(1664525,seed)+1013904223>>>0;let live=seed/4294967296<q;if(live)count++;return dot(52+(i%10)*21,44+Math.floor(i/10)*21,7,live?ice:'#d6e2f0','none')});
 return frame(points+txt(146,268,'剩余 '+count+' 个',navy)+plot(330,57,222,168,z=>2**(-5*z),u,'t','未衰变比例',0,1,sea)+txt(445,268,'五个半衰期',sea,14),
 [['经过时间',num(T*5*u,1)+' 天'],['理论剩余',num(q*100,1)+'%'],['样本剩余',count+' 个']],5*T,'天')
});
// 拓展模型，收录慢放光钟、微观结构示意及可定量控制的实验。
simDef('relativity','运动中的光钟',4,'relative','在飞船上，光垂直往返于两面平行镜之间。地面观察者看到光走斜线。设光钟本身一次往返为 1 μs。','增大相对速度，对地面观察者而言光会变快吗？','两种惯性系测量的真空光速都是 c。地面系中光程更长，同一光钟完整往返的地面时间会更长。',[['相对速度','倍光速',0,.95,.05,.65]],([b],u)=>{
 let g=1/Math.sqrt(1-b*b),H=Math.min(86,136/Math.max(.01,g*b)),D=H*g*b,x=294-D+2*D*u,f=1-Math.abs(1-2*u),y=138-f*H;
 return frame(txt(305,25,'地面参考系',navy,16)+pathD(`M${294-D} 138L294 ${138-H}L${294+D} 138`,ice,2,'none','5 4')+rect(x-30,138,60,7,navy)+rect(x-30,131-H,60,7,navy)+dot(x,y,6,'#ffb928')+arr(488,108,488+86*b,108,fire)+txt(523,88,'v = '+num(b)+'c',fire)+line(28,168,582,168,'#adbed4',1)+
 txt(120,209,'飞船钟',sea)+rect(189,196,320*u,13,'#64c9ad','none')+txt(537,210,num(u)+' μs',sea,14)+txt(120,254,'地面系',ice)+rect(189,241,320*u,13,'#6ba0f0','none')+txt(537,255,num(g*u)+' μs',ice,14),
 [['飞船钟读数',num(u,3)+' μs'],['地面时间',num(g*u,3)+' μs'],['放慢因子 γ',num(g,3)]],g,'μs')
});
simDef('solar','屋顶光伏的能量账本',1,'renew','取 10 m² 光伏板的简化晴天模型，日出 6 时，日落 18 时。太阳辐照度随白天进程按正弦变化。','提高效率与增加峰值辐照度，都能使全天发电量增加吗？','在这个模型中，日发电量等于输出功率曲线下的面积。只改变其中一个因素，面积与该因素成正比。实际还会受温度、遮挡等影响。',[['峰值辐照度','W/m²',200,1000,50,800],['发电效率','%',10,35,1,20]],([p,e],u)=>{
 const s=sn(pi*u),x=38+240*u,y=138-88*s,M=p/100*e/100,E=M*(12/pi)*(1-cs(pi*u));
 return frame(pathD('M38 138Q158 -38 278 138','#afc1da',1.6,'none','6 5')+dot(x,y,16,'#ffbd41','#ed8c18',2)+seq(8,i=>line(x+21*cs(tau*i/8),y+21*sn(tau*i/8),x+25*cs(tau*i/8),y+25*sn(tau*i/8),'#ed8c18',2))+
 rect(124,215,50,31,'#6e8aac')+line(57,246,260,246)+pathD('M66 233L100 170H228L249 233Z',navy,2.4,'#416ab1')+seq(4,i=>line(124+27*i,171,105+36*i,232,'#bde6fc',1.6))+line(83,201,238,201,'#bde6fc')+txt(152,272,Math.floor(6+u*12)+' 时 '+Math.floor((u*12%1)*60)+' 分',navy,15)+
 plot(354,71,205,140,z=>M*sn(pi*z),u,'t','发电功率 P',0,M)+txt(361,240,'日出',navy,13)+txt(541,240,'日落',navy,13),
 [['当前功率',num(M*s,2)+' kW'],['累计发电量',num(E,2)+' kW·h'],['全天发电量',num(24*M/pi,2)+' kW·h']],12,'小时')
});
simDef('oil','从一滴油估计分子尺度',3,'oil','油膜俯视图缓慢展开，右侧给出单分子层侧视示意。最终读数由纯油酸体积和稳定面积计算。1 nL = 10⁻¹² m³。','同一滴油，若没有等它完全展开就读取了较小面积，估算结果偏大还是偏小？','d = V/S。面积被低估会使直径估计偏大。该过程示意不按真实扩散速度或分子比例绘制。',[['纯油酸体积','nL',5,80,5,20],['稳定膜面积','cm²',100,800,25,400]],([v,s],u)=>{
 let d=10*v/s,R=98*Math.sqrt(s/800)*(.14+.86*Math.min(1,(1-Math.exp(-6*u))*1.025));
 return frame(rect(32,23,240,238,'#cde8fd')+seq(11,i=>line(52+20*i,23,52+20*i,260,'#a3ccea',1)+line(32,42+20*i,271,42+20*i,'#a3ccea',1))+
 dot(152,142,R,'#fed774','#d89225')+txt(152,285,'水面俯视图',navy,15)+txt(458,56,'单分子层 · 侧视',navy,16)+rect(324,179,255,57,'#9ecff4','none',0)+seq(9,i=>{let x=344+21*i;return pathD(`M${x} 171l5-12-8-11 8-12-8-11 6-12`,fire,3)+dot(x,171,7,'#ffd562')})+
 line(536,112,557,112)+line(536,179,557,179)+arr(547,145,547,113,navy,1.8)+arr(547,145,547,178,navy,1.8)+txt(565,152,'d')+txt(444,215,'水'),
 [['稳定面积',s+' cm²'],['估计厚度',num(d,3)+' nm'],['纯油酸体积',v+' nL']],5,'演示')
});
simDef('molecular','分子间的引力和斥力',3,'intermol','沿图中横轴缓慢改变分子间距，观察力的方向和势能。用归一化的近似势能曲线示意，非真实分子运动轨迹。','间距达到 r₀ 时，势能是否为零？再靠近会怎样？','把无穷远选为零点时，平衡处势能最低且为负。继续压近，需要克服斥力做功，势能上升。',[['最小间距','倍 r₀',.85,1.45,.05,.9]],([m],u)=>{
 let d=2.4-(2.4-m)*(1-cs(tau*u))/2,U=r=>r**-12-2*r**-6,F=12*(d**-13-d**-7),x=100+d*85,f=Math.sign(F)*Math.min(45,10*Math.sqrt(Math.abs(F))),a=(d-.85)/(2.4-.85);
 return frame(dot(100,117,25,'#7db9ff')+dot(x,117,25,'#ffc482')+arr(100,117,100-f,117,navy,3)+arr(x,117,x+f,117,navy,3)+line(100,166,x,166,'#65829d')+txt((100+x)/2,193,num(d,2)+' r₀')+txt(173,244,Math.abs(F)<1e-7?'平衡':F>0?'斥力占优':'引力占优',fire,19)+plot(359,56,202,161,z=>U(.85+1.55*z),a,'r','相对势能',-1.15,2,sea)+txt(456,259,'最低点 r = r₀',navy,14),
 [['距离比 r/r₀',num(d,3)],['相对势能',num(U(d),3)],['合分子力',Math.abs(F)<1e-7?'零':F>0?'斥力':'引力']],6,'演示')
});
simDef('matter','晶体的熔化过程',3,'matter','简化为冰从 −10 ℃ 开始受热，熔点 0 ℃，熔化后升至 20 ℃。忽略散热，按标准大气压计算。','为什么曲线在 0 ℃ 附近有平台？若增大加热功率呢？','熔化时吸热改变微观结构，温度暂时不变。平台历时等于质量乘熔化热再除以功率，功率越大平台越短。',[['冰的质量','g',20,200,10,100],['加热功率','W',100,800,25,400]],([m,p],u)=>{
 const e=439*u,temp=z=>439*z<21?-10+439*z/2.1:439*z<=355?0:(439*z-355)/4.2,mu=Math.max(0,Math.min(1,(e-21)/334)),T=439*m/p;
 return frame(rect(35,46,218,185,'#dcefff')+seq(42,i=>{let a=53+i%7*30,b=63+Math.floor(i/7)*30,s=(i*17%42)<mu*42?1:0;return dot(a+(s?11:1.5)*cs(i+u*60),b+(s?10:1.5)*sn(1.7*i+u*73),8,s?ice:'#a6c7f3','#406d99',1.4)})+
 txt(143,263,mu<=0?'固态':mu>=1?'液态':'固液共存',navy,17)+plot(332,53,222,157,temp,u,'t','温度 / ℃',-10,20,ice)+txt(440,260,'熔化平台约 '+num(334*m/p,1)+' s',sea,15),
 [['温度',num(temp(u),1)+' ℃'],['已熔化',num(100*mu,1)+'%'],['吸热',num(e*m/1000,2)+' kJ']],T)
});
simDef('vapor','蒸发与凝结的动态平衡',3,'liquid','密闭容器中有足量液态水，水面上方最初无水蒸气。用简化曲线表示蒸发与凝结逐渐平衡的过程。','达到饱和后，水面上的分子还会进出吗？换更高温度呢？','饱和状态下进出液面的平均速率相等，仍有分子交换。温度升高，水的饱和蒸气压升高。',[['温度','℃',10,40,10,20]],([t],u)=>{
 let p=[1.23,2.34,4.24,7.38][t/10-1],f=z=>(1-Math.exp(-6*z))/(1-Math.exp(-6)),n=roundInt(p*6*f(u));
 function roundInt(x){return Math.round(x)}
 return frame(rect(29,31,235,216,'#fff')+rect(31,161,231,84,'#a6cff7','none',2)+seq(n,i=>dot(45+(i*117.2+35*sn(i+45*u)+60)%198,91+49*cs(u*29+i*1.82),3.5,ice,'none'))+
 seq(8,i=>dot(55+25*i,161+24*sn(30*u+(i%2)*pi),4.5,i%2?fire:ice,'none'))+txt(146,225,'液态水')+plot(344,60,209,151,z=>p*f(z),u,'t','水蒸气压',0,7.6)+txt(450,257,'饱和值 '+p+' kPa',sea),
 [['温度',t+' ℃'],['模拟水汽压',num(p*f(u))+' kPa'],['饱和汽压',p+' kPa']],6,'演示')
});
simDef('scatter','α 粒子的散射',4,'atom','重核固定，轻粒子受库仑斥力。橙线是由反平方斥力得到的双曲线轨迹，虚线表示入射、出射方向。距离与动能使用相对单位。','保持动能不变，把入射路径与原子核的垂直距离调小。什么情况下会大角度偏转？','偏心距越小，越有机会接近原子核，偏转角越大。强烈偏转仅在靠近小而集中的正电荷时出现。',[['入射偏心距 b','',.15,3,.05,.55],['入射动能','相对值',1,5,.25,1.5]],([b,k],u)=>{
 let a=1/k,e=Math.sqrt(1+(b/a)**2),H=Math.acosh((7/a-1)/e),X=218,Y=146,ang=2*Math.atan2(a,b),d=pi/2+ang/2;
 const point=z=>{
  let target=(1-2*z)*(e*Math.sinh(H)+H),h=(1-2*z)*H;
  for(let i=0;i<8;i++)h-=(e*Math.sinh(h)+h-target)/(e*Math.cosh(h)+1);
  let x=a*(e+Math.cosh(h)),y=b*Math.sinh(h);
  return [X+18*(x*cs(d)-y*sn(d)),Y-18*(x*sn(d)+y*cs(d))]
 };
 let p=point(u);
 return frame(line(52,Y-b*18,X+26,Y-b*18,'#91a8be',1.7,'4 5')+line(X-18*b*sn(ang),Y-18*b*cs(ang),X-18*b*sn(ang)+120*cs(ang),Y-18*b*cs(ang)-120*sn(ang),'#91a8be',1.7,'4 5')+line(X,Y,p[0],p[1],'#8dabc9',1,'3 3')+pathD(curveD(point,140),fire,2.8)+dot(X,Y,5,ice,navy,1.2)+dot(...p,4.2,'#ffb13c',navy,1)+txt(473,75,'偏转角')+txt(477,110,num(ang*180/pi,1)+'°',fire,25)+txt(470,168,'●  正电原子核',ice,16)+txt(471,202,'●  α 粒子',fire,16)+txt(438,266,'忽略原子核反冲与电子影响','#678099',14),
 [['最近距离',num(a*(1+e),3)],['偏转角',num(ang*180/pi,1)+'°'],['入射偏心距',b]],7,'演示')
});
simDef('mass','质量亏损与能量转化',4,'binding','观察静质量总和的减少量与释放能量的对应关系。动画表示各部分能量的转移，时间进度仅示意。','如果质量亏损加倍，总释放能量和能够转化的电能各怎样变化？','总释放能量由 Δmc² 决定。效率不变时，有用电能与释放能量都加倍，其余能量也要计入收支。',[['质量亏损','ng',1,10,1,4],['转换效率','%',10,50,5,35]],([m,e],u)=>{
 // 1 ng = 10⁻¹² kg
 let total=m*90,energy=e/100*total,v=280*m/10;
 return frame(txt(295,39,'能量守恒 · 1 ng 对应约 90 kJ')+txt(104,102,'释放能量')+rect(165,83,304,24,'#e1ebf8','none')+rect(165,83,v,24,ice,'none')+txt(524,102,total+' kJ',ice)+arr(296,118,296,151,navy)+
 txt(104,186,'转化分配')+rect(165,166,v*(1-u),24,'#a4c4ec','none')+rect(165+v*(1-u),166,u*v*e/100,24,sea,'none')+rect(165+v*(1-u+u*e/100),166,u*v*(1-e/100),24,fire,'none')+
 txt(153,239,'● 待转化',ice)+txt(302,239,'● 电能',sea)+txt(445,239,'● 其他形式',fire),
 [['总释放能量',num(total)+' kJ'],['最终电能',num(energy)+' kJ'],['其余能量',num(total-energy)+' kJ']],4,'演示')
});
simDef('quark','质子与中子里的电荷',4,'particle','用三只圆点表示价夸克。播放过程按顺序累加它们的电荷，位置仅为示意。','把一个下夸克换成上夸克，电荷总数会增加多少？','上夸克带 +2e/3，下夸克带 −e/3，差为一个元电荷。质子含两个上夸克和一个下夸克，中子则相反。',[['上夸克个数','个',1,2,1,2]],([n],u)=>{
 let step=Math.min(3,Math.floor(4*u)),sum=2*Math.min(n,step)-Math.max(0,step-n);
 return frame(dot(169,145,110,'#e3eeff','#708ebc',2)+txt(455,55,n===2?'质子  uud':'中子  udd',navy,19)+seq(3,i=>{
 let x=169+58*cs(i*tau/3-pi/2),y=145+58*sn(i*tau/3-pi/2),up=i<n,color=i>=step?'#b9c9dd':up?fire:ice;
 return dot(x,y,29,color)+txt(x,y+7,up?'u':'d','white',22)+txt(455,98+i*37,(up?'u    +2/3':'d    −1/3')+' e',i<step?navy:'#91a6bd',17)
 })+line(371,192,544,192)+txt(455,224,'累计 '+(sum%3?sum+'/3':sum/3)+' e',sea,21),
 [['上夸克',n+' 个'],['下夸克',3-n+' 个'],['总电荷',n===2?'+e':'0']],4,'演示')
});
simDef('drive','受迫振动与共振',2,'resonance','固有频率为 1 Hz，正弦驱动力幅度固定。左侧是稳定后的振动，右侧是振幅随驱动频率变化的曲线。','先固定较小的阻尼，慢慢将驱动频率从 0.2 Hz 调到 2 Hz。阻尼增大后峰值如何变化？','弱阻尼时靠近固有频率，振幅明显增大。增大阻尼会降低峰值并让共振峰变宽。',[['驱动频率','Hz',.2,2,.05,1],['阻尼比','',.05,.5,.05,.1]],([f,z],u)=>{
 let amp=x=>1/Math.hypot(1-x*x,2*z*x),a=amp(f),x=154+10*a*sn(tau*u*3-Math.atan2(2*z*f,1-f*f));
 return frame(rect(14,94,12,87,navy)+line(22,179,290,179)+line(154,77,154,192,'#94acc9',1.5,'5 5')+springD(26,145,x-52)+rect(x-26,118,52,60,'#ffc884')+txt(152,54,'稳态受迫振动')+txt(155,225,'固有频率 1 Hz',navy,15)+plot(351,77,200,138,w=>amp(w*2),f/2,'f','相对振幅',0,10.4,sea)+line(451,65,451,215,'#91a9bf',1.1,'5 6')+txt(451,245,'1 Hz',navy,14),
 [['驱动频率',f+' Hz'],['振动周期',num(1/f)+' s'],['放大倍数',num(a)+' 倍']],3/f)
});
simDef('oscillator','LC 回路的能量交换',1,'lc','理想无损振荡回路，初始时电容器充满电。电场能和磁场能之和始终不变。','经过四分之一个周期，为什么电荷为零而电流最大？','电场能全部转入线圈的磁场。磁场能与电流平方成正比，因此此刻电流绝对值最大。',[['电感','mH',2,20,1,10],['电容','μF',10,200,10,40]],([l,c],u)=>{
 const q=cs(tau*u),i=sn(tau*u),T=tau*Math.sqrt(l*c*.001);
 return frame(pathD('M74 128V59H143 M243 59H302V224H74V160',navy,2.6)+coil(143,59,100,ice)+line(42,128,106,128,fire,5)+line(42,160,106,160,ice,5)+txt(191,30,'L')+txt(30,150,'C')+
 seq(5,k=>k/5+.02<Math.abs(q)?txt(49+k*12,119,q>0?'+':'−',fire,15)+txt(49+k*12,183,q>0?'−':'+',ice,15):'')+
 arr(302,143,302,143+58*i,sea,4)+txt(191,149,`q/Q = ${num(q)}`)+
 rect(401,50,53,170,'white','#c6d6eb')+rect(492,50,53,170,'white','#c6d6eb')+rect(401,220-170*q*q,53,170*q*q,fire,'none')+rect(492,220-170*i*i,53,170*i*i,ice,'none')+txt(427,248,'电场能')+txt(518,248,'磁场能'),
 [['电场能占比',num(q*q*100,1)+'%'],['磁场能占比',num(i*i*100,1)+'%'],['周期',num(T,3)+' ms']],T,'ms')
});
simDef('transformer','变压器的匝数比',1,'transform','原线圈电压有效值为 6 V，频率 50 Hz。闭合铁芯内交变磁通使两侧线圈产生感应电动势，忽略损耗。','副线圈匝数加倍时，输出电压和交流频率怎样变化？','每匝磁通变化率相同，所以电压和匝数同比变化。两侧交变磁通的变化频率相同，均为 50 Hz。',[['原线圈匝数','匝',20,120,10,60],['副线圈匝数','匝',20,120,10,40]],([m,n],u)=>{
 let E=6*n/m,f=sn(tau*u);
 function winding(x,k,c){return seq(k,i=>rect(x-31,145-k*5+i*10,62,10,c,navy,4,1.45))}
 return frame(rect(73,46,191,194,'#c8daef',navy,11,2.5)+rect(114,81,109,124,'#f3f8ff',navy,5)+winding(93,m/10,'#f5ac6d')+winding(244,n/10,'#7ab2ec')+
 arr(168,64,168+54*cs(tau*u),64,sea,3)+arr(168,222,168-54*cs(tau*u),222,sea,3)+txt(169,143,'交变',sea)+txt(169,165,'磁通',sea)+
 txt(90,267,'原线圈',fire)+txt(250,267,'副线圈',ice)+plot(346,51,215,72,z=>sn(tau*z),u,'t','原电压  6 V',-1,1,fire)+plot(346,178,215,72,z=>sn(tau*z),u,'t','副电压  '+num(E)+' V',-1,1,ice)+txt(438,281,'波形按各自峰值归一化','#537097',13),
 [['输出有效值',num(E)+' V'],['输出瞬时值',num(E*Math.SQRT2*f)+' V'],['频率','50 Hz']],20,'ms')
});

// 同一运动在两个参考系中的位置。两车的中心从同一横坐标出发。
simDef('train','两列车与参考系',0,'model','两车在平行轨道上匀速行驶，向右为正。上下两个画面同时记录车身中心的位置，车身长度仅为示意。','保持甲车 25 m/s，先把乙车调到 25 m/s，再调到 −18 m/s。从乙车上看，甲车怎样运动？','速度相同时两车相对静止。若乙车向左行驶，甲车相对乙车的速度为 25 − (−18) = 43 m/s。车站也会以 18 m/s 向右移动。',[['甲车对地速度','m/s',-30,30,1,25],['乙车对地速度','m/s',-30,30,1,18]],([a,b],u)=>{
 const t=5*u,scale=.75,at=v=>305+v*t*scale;
 function car(x,y,c,label,v){
  const flip=v<0?-1:1;
  return `<g transform="translate(${x} ${y})scale(${flip} 1)">${pathD('M-38 8V-9Q-38-14-32-14H18Q27-14 31-7L38 2Q41 9 35 9H-36Z',navy,1.6,'#fff')+pathD('M-36 2H37L37 7H-36Z',c,1,c)+seq(4,j=>rect(-31+12*j,-10,9,8,'#698ebc','none',2))+pathD('M18-10H25L31-2H18Z',navy,1.3,navy)+dot(-23,10,3.5,navy)+dot(23,10,3.5,navy)}</g>`+txt(x-55,y+5,label,c,16)+dot(x,y+5,3.4,'white',navy,1.3)
 }
 function view(y,reference,name){
  return rect(8,y+2,594,135,'#ffffffbb','#ccddee',9,1)+txt(23,y+26,name,navy,16,'start')+txt(582,y+26,reference===0&&name==='地面观察'?'向右为正 →':'甲相对乙  '+(a-b)+' m/s',sea,15,'end')+
  line(305,y+37,305,y+120,'#7e9ebf',1.3,'4 4')+
  [68,115].map(z=>line(23,y+z,587,y+z,'#7b91a5',2.2)+seq(22,i=>line(33+25*i+(-reference*t*scale%25+25)%25,y+z+3,37+25*i+(-reference*t*scale%25+25)%25,y+z+3,'#a0b4cc',2))).join('')+
  car(at(a-reference),y+54,fire,'甲',a)+car(at(b-reference),y+101,ice,'乙',b)
 }
 return frame(view(0,0,'地面观察')+view(147,b,'乙车观察'),[['甲对地位移',num(a*t)+' m'],['乙对地位移',num(b*t)+' m'],['甲相对乙位移',num((a-b)*t)+' m'],['甲相对乙速度',(a-b)+' m/s']],5)
});


simDef('meter','伏安法的两种接线',1,'meter','两电路均接 1.5 V 理想电源。比较电流表内接和外接时，电压读数除以电流读数得到的电阻。橙点仅示意干路电流方向。','把待测电阻从很小逐渐调大。哪种接法的相对误差更小？','内接时电流表分压，R测 = Rₓ + Rₐ，测量偏大。外接时电压表分流，R测 = RₓRᵥ/(Rₓ+Rᵥ)，测量偏小。小电阻通常宜外接，大电阻通常宜内接。',[['待测电阻 Rₓ','Ω',1,200,1,10],['电流表内阻','Ω',.5,5,.5,1],['电压表内阻','Ω',500,3000,100,1000]],([r,a,v],u)=>{
 let inside=r+a,out=r*v/(r+v),p=100*a/r,m=100*(r-out)/r;
 const circuit=(offset,isIn)=>{
  let l=isIn?51:132,X=(l+266)/2,I=1.5/(isIn?inside:a+out),V=isIn?1.5:I*out;
  return `<g transform="translate(${offset} 3)">${rect(2,2,292,280,'#ffffffdc','#ccdcef',10,1)+txt(148,27,isIn?'电流表内接':'电流表外接',navy,17)+
   pathD('M31 143V112H272V182H31V154',navy,2.3)+pathD(`M${l} 112V63H266V112`,sea,2.1)+
   line(16,143,46,143,navy,3.2)+line(24,154,38,154,navy,3.2)+txt(58,144,'+',fire,15)+txt(58,162,'−',ice,15)+
   dot(l,112,3,navy)+dot(266,112,3,navy)+dot(X,63,17,'#e7f9f3',sea)+txt(X,69,'V',sea,16)+
   dot(92,112,17,'#e5edff',ice)+txt(92,118,'A',ice,16)+rect(160,100,80,24,'#ffdab7',navy,2)+txt(200,117,'Rₓ',navy,15)+
   seq(4,j=>dot(268-231*((j+u)/4),182,3.8,fire,'none'))+txt(150,211,`${num(V,3)} V  ·  ${num(I*1000,2)} mA`,navy,15)+
   txt(148,239,'测得 '+num(isIn?inside:out,3)+' Ω',navy,17)+txt(148,266,(isIn?'偏大 '+num(p,2):'偏小 '+num(m,2))+'%',isIn?fire:sea,15)}</g>`
 };
 return frame(circuit(5,true)+circuit(309,false),[['真值',r+' Ω'],['内接误差','+'+num(p,2)+'%'],['外接误差','−'+num(m,2)+'%'],['偏差较小',Math.abs(p-m)<1e-8?'相同':p<m?'内接':'外接']],3,'演示')
});
simDef('doppler','移动声源与多普勒效应',2,'doppler','空气静止，声速为 340 m/s。橙色声源在两位静止的听者之间运动。每一圈波前都从发声时的位置向外传播，时间已放慢。','令声源向右运动。比较前后波峰的间距和两人的听觉频率，再把速度改为反向。','声源每个周期都向前移动，前方波长变短、频率升高，后方相反。声源反向时，左右听者接收的频率互换。',[['声源速度','m/s',-160,160,10,80],['发声频率','Hz',200,600,20,400]],([speed,f],u)=>{
 const t=u*.025,S=29,x0=305-S*speed*.0125,X=x0+t*speed*S,L=(340+speed)/f,R=(340-speed)/f;
 let rings='';
 for(let i=-36;i<=Math.floor(t*f);i++){
  let time=i/f,x=x0+S*speed*time,r=S*340*(t-time);
  if(r<580)rings+=dot(x,145,Math.max(.1,r),'none','#7da8db',1.55)
 }
 let left=340/L,right=340/R;
 return frame(`<svg x="10" y="41" width="590" height="206" overflow="hidden"><g transform="translate(-10 -41)">${rings}</g></svg>`+
  rect(7,5,596,32,'#f6fbff','none')+txt(88,27,'左侧听者',navy)+txt(525,27,'右侧听者',navy)+txt(305,27,'声源 '+f+' Hz',fire)+
  line(51,145,559,145,'#a0b3c9',1,'4 6')+dot(X,145,12,fire)+dot(X,145,4,'white','none')+arr(X,117,X+speed*.47,117,fire,3)+
  [51,559].map(x=>dot(x,145,11,navy,'#fff',2)+dot(x,145,4,'white','none')).join('')+
  txt(90,274,num(left,1)+' Hz',ice,18)+txt(305,274,'声速不变',navy,15)+txt(523,274,num(right,1)+' Hz',ice,18),
  [['左侧波长',num(L,3)+' m'],['右侧波长',num(R,3)+' m'],['左侧接收',num(left,1)+' Hz'],['右侧接收',num(right,1)+' Hz']],25,'ms')
});
simDef('isobar','气体做功与热量收支',3,'first','一定量的单原子理想气体从 3 L 开始，在恒压下缓慢膨胀或压缩。阴影面积大小对应功的绝对值。用 ΔU = Q + W外，热量吸收为正，外界做功为正。','将体积变化量从 +1 L 改为 −1 L。气体放热还是吸热？外界对气体做正功还是负功？','恒压压缩时温度降低、内能减小，外界对气体做正功，气体放出更多热量。这里采用单原子理想气体模型 ΔU = 1.5pΔV，计算功时 1 kPa·L = 1 J。',[['恒定压强','kPa',60,200,10,100],['最终体积变化','L',-2,2,.25,1]],([p,d],u)=>{
 let V=3+d*u,W=p*d*u,top=234-V*33,X=344+V*43,X0=344+3*43,Y=235-p*.84;
 return frame(rect(43,top,182,234-top,'#d4e9fc','none',0)+pathD('M40 38V235H228V38',navy,3)+rect(42,top-9,184,12,'#8da2b9',navy,2)+
 seq(22,i=>dot(55+(i*73%157),top+8+(V*33-16)*(.5+.47*sn(i*6.8+u*16)),3.4,ice,'none'))+
 arr(134,top-45,134,top-14,navy)+txt(132,264,num(V,2)+' L')+
 arr(344,236,593,236,navy,1.8)+arr(344,236,344,38,navy,1.8)+txt(356,27,'p / kPa',navy,15)+txt(575,270,'V / L',navy,15)+
 rect(Math.min(X0,X),Y,Math.abs(X-X0),235-Y,d<0?'#b9d8fc':'#ffd49e','none',0)+line(344,Y,576,Y,'#a2b5cf',1.4,'5 5')+
 line(X0,235,X0,Y,'#8299b4',1.6,'4 3')+arr(X0,Y,X,Y,fire,3.2)+dot(X,Y,5,fire)+txt(319,Y+6,p,navy,14)+
 seq(5,i=>txt(344+(i+1)*43,255,i+1,navy,13))+txt(468,38,Math.abs(W)<1e-8?'尚未做功':W>0?'膨胀':'压缩',navy,16),
 [['气体对外做功',num(W)+' J'],['外界做功',num(-W)+' J'],['吸收热量 Q',num(W*2.5)+' J'],['内能变化',num(W*1.5)+' J']],6,'演示')
});
simDef('levels','氢原子能级与光谱线',4,'bohr','设置终态和跨越的能级数，观察一次向低能级跃迁放出的光子。能级按序排列，线距和跃迁时间为示意。','保持终态 n = 2，依次将初态设为 3、4、5。光子的能量和波长怎样变化？','能级差越大，光子能量越大，波长越短。用 Eₙ = −13.6/n² eV 和 hc ≈ 1240 eV·nm，可得到约 656、486、434 nm 的三条巴耳末谱线。',[['终态能级','',1,3,1,2],['跨越级数','级',1,3,1,1]],([n,span],u)=>{
 const m=n+span,energy=k=>-13.6/(k*k),E=energy(m)-energy(n),wave=1240/E,
 color=wave<380?'#8850d8':wave>780?'#a74c44':`hsl(${Math.max(0,Math.min(266,263-(wave-390)*.97))} 83% 45%)`,
 y=k=>260-42*(k-1),Y=y(n),P=y(m),z=Math.max(0,(u-.34)/.66),x=302+222*z;
 return frame(seq(6,i=>{let k=i+1,c=k===n||k===m?navy:'#98adc6';return line(126,y(k),275,y(k),c,2.2)+txt(35,y(k)+5,'n='+k,c,14)+txt(87,y(k)+5,num(energy(k),2),c,14)})+
 txt(91,27,'能量 / eV',navy,15)+arr(205,P+3,205,Y-4,fire,2.8)+dot(205,u<.34?P:Y,7,ice)+txt(437,51,`n = ${m} → n = ${n}`,navy,19)+
 txt(437,86,wave<380?'紫外线':wave>780?'红外线':'可见光',color,18)+
 (u<.34?txt(434,145,'原子处于激发态',navy,15):pathD(curveD(w=>[x+64*w,146-15*sn(tau*w*(2+600/wave))*sn(w*pi)],100),color,2.8))+
 txt(437,211,num(wave,1)+' nm',color,23)+txt(437,254,'光子能量 '+num(E,3)+' eV',navy,16),
 [['初态能量',num(energy(m),3)+' eV'],['终态能量',num(energy(n),3)+' eV'],['光子能量',num(E,3)+' eV'],['波长',num(wave,1)+' nm']],4,'演示')
});

// 仅处理数值算式，逐项识别符号，不执行用户输入的代码。
function mathValue(raw){
 const r=String(raw).trim();
 if(!r||r.length>80||/\d\s+\d/.test(r))return NaN;
 const s=r.replace(/²/g,'^2').replace(/³/g,'^3').normalize('NFKC').replaceAll('−','-').replace(/\s+/g,'').replaceAll('×','*').replaceAll('÷','/').replace(/sqrt/gi,'√').replace(/pi/gi,'π');
 let i=0;
 function take(ch){if(s[i]===ch){i++;return true}return false}
 function number(){
  if(take('π'))return Math.PI;
  if(take('√'))return Math.sqrt(number());
  if(take('(')){const n=sum();if(!take(')'))throw Error();return n}
  const hit=s.slice(i).match(/^(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?/i);
  if(!hit)throw Error();i+=hit[0].length;const v=Number(hit[0]);if(!Number.isFinite(v))throw Error();return v
 }
 function factor(){
  if(take('-'))return -factor();
  if(take('+'))return factor();
  let n=number();
  if(take('^')){let k=factor();if(n===0&&k<=0)throw Error();n=Math.pow(n,k)}
  if(!Number.isFinite(n))throw Error();return n
 }
 function product(){
  let n=factor();
  while(i<s.length){
   if(take('*'))n*=factor();
   else if(take('/')){let v=factor();if(v===0)throw Error();n/=v}
   else if('π√('.includes(s[i]))n*=factor();
   else break
  }
  return n
 }
 function sum(){
  let n=product();
  while(i<s.length){
   if(take('+'))n+=product();else if(take('-'))n-=product();else break
  }
  return n
 }
 try{let v=sum();return i===s.length&&Number.isFinite(v)?v:NaN}catch{return NaN}
}
function numberDisplay(q){
 const long=String(q.val).split('.')[1]?.length>6;
 if(subject==='math'&&long){
  for(let d=2;d<=500;d++){
   let n=Math.round(q.val*d);if(Math.abs(q.val-n/d)<1e-8)return n+'/'+d;
  }
  if(q.id==='distance3-4')return '12/√26 ≈ '+num(q.val,5)
 }
 return q.val+(q.unit?' '+q.unit:'')
}
function symbols(){
 return `<div class="mathkeys">${['√','π','(',')','/','^','−','×'].map(x=>act('symbol',x,'symbol',x,'aria-label="插入 '+x+'"')).join('')}</div>`
}
function insertSymbol(x){
 const field=$('#entry');if(!field||field.disabled)return;
 let a=field.selectionStart,b=field.selectionEnd,v=field.value.slice(a,b),str=x==='√'&&v?'√('+v+')':x;
 if(field.value.length-b+a+str.length>field.maxLength)return;
 field.setRangeText(str,a,b,'end');field.focus();field.dispatchEvent(new Event('input',{bubbles:true}))
}
function mathQuestionPlot(id){
 if(id!=='indtest-4')return '';
 return `<div class="tablewrap"><table><caption>某校 100 名学生的匿名调查</caption><tr><th>运动情况</th><th>睡眠充足</th><th>睡眠不足</th><th>总计</th></tr><tr><th>规律运动</th><td>30</td><td>20</td><td>50</td></tr><tr><th>其他</th><td>20</td><td>30</td><td>50</td></tr><tr><th>总计</th><td>50</td><td>50</td><td>100</td></tr></table></div>`
}
function mathSpot(i){
 const drawings=[
 `<path d="M16 56Q27 20 53 16Q78 11 89 28Q111 44 96 67Q81 86 55 86Q26 89 16 56Z" fill="#bedbff" stroke="none"/>
 <g transform="rotate(-10 63 50)"><rect x="20" y="22" width="48" height="54" rx="10" fill="#ffaf57"/><path d="M21 66h46q0 9-8 9H29q-8 0-8-9Z" fill="#ff753e"/><path d="M31 36q5-5 10 5t9 10l6-3m-27 6q6 3 12-7l8-11q3-4 7 0" stroke="${ink}" stroke-width="4.2" fill="none"/></g>
 <g transform="rotate(14 78 53)"><rect x="59" y="35" width="44" height="48" rx="8" fill="#faffff"/><path d="M70 52h22m-22 9h22" stroke-width="4"/></g>${twinkle(94,20,5)}${twinkle(16,78,4)}`,
 `<path d="M22 16v66h91" fill="none"/><path d="M14 24l8-11 8 11M102 74l11 8-11 8"/>
 <path d="M26 72 Q49 -7 69 49T111 23" stroke="${ink}" stroke-width="8.2"/><path d="M26 72 Q49 -7 69 49T111 23" stroke="#ff8154" stroke-width="4.3"/>
 <circle cx="51" cy="29" r="6" fill="#ffd34e"/><circle cx="87" cy="75" r="6" fill="#83c9fc"/>${twinkle(80,19,5)}`,
 `<circle cx="64" cy="50" r="39" fill="#f2feff"/><path d="M13 56h101M47 9v84" stroke-width="1.6"/><path d="M47 56l36-31v31Z" fill="#ffd066"/><path d="M47 56l36-31M77 24l7 0-2 8" stroke-width="4.3"/><path d="M60 44q6 2 6 12" stroke="#cb612a" stroke-width="2.4"/><circle cx="47" cy="56" r="4" fill="#1796ad"/>${twinkle(109,30,5)}${twinkle(22,80,4)}`,
 `<path d="M20 35 56 15 101 31 65 52Z" fill="#fff9ce"/><path d="M20 35v40l45 17V52Z" fill="#ffca4f"/><path d="M65 52v40l36-20V31Z" fill="#fa8c44"/><path d="M56 15v40l45 17M56 55 20 75" stroke-dasharray="4 4" stroke-width="1.75"/><path d="M20 75l81-44" stroke="#3461a2" stroke-width="3"/><circle cx="101" cy="31" r="4.5" fill="#fff"/>${twinkle(111,56,5)}${twinkle(24,15,4)}`,
 `<g transform="rotate(-25 64 51)"><ellipse cx="64" cy="51" rx="51" ry="28" fill="#fcfbff"/><path d="M21 51 76 24 107 51Z" fill="#d2bbff"/><path d="M21 51 107 51" stroke-dasharray="5 4"/><circle cx="21" cy="51" r="5.5" fill="#ffae36"/><circle cx="107" cy="51" r="5.5" fill="#ffae36"/><circle cx="76" cy="24" r="6" fill="#966de9"/></g>${twinkle(26,22,4)}${twinkle(94,82,5)}`,
 `<path d="M19 85h91" stroke-width="3"/><rect x="24" y="57" width="20" height="26" rx="4" fill="#f7c658"/><rect x="51" y="34" width="21" height="49" rx="4" fill="#4ec49e"/><rect x="79" y="44" width="20" height="39" rx="4" fill="#8ec8f6"/><path d="M31 34l27-21 32 11"/><circle cx="31" cy="34" r="4.5" fill="white"/><circle cx="58" cy="13" r="4.5" fill="white"/><circle cx="90" cy="24" r="4.5" fill="white"/>${twinkle(110,32,4)}`
 ];
 return `<svg viewBox="0 0 126 102" class="spot" aria-hidden="true" stroke="${ink}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" fill="none">${drawings[i]}</svg>`
}
function mathSky(){
 let c=Math.sqrt(198**2-87**2);
 return `<svg class="home-sky mathsky" viewBox="0 0 766 325" preserveAspectRatio="xMaxYMax meet" aria-hidden="true">
 <defs><linearGradient id="greenhaze"><stop stop-color="#b8e0da" stop-opacity="0"/><stop offset=".35" stop-color="#99d9ce"/><stop offset="1" stop-color="#84c6ba"/></linearGradient></defs>
 ${skyCloud(120,52,.78)}${skyCloud(617,39,.83)}
 <path d="M-35 317L84 261l49-4 51-59 53 29 62 37 41-10 77 23 115 3 65-23 35 5 84-85 31 28 20-5v139H-35Z" fill="url(#greenhaze)"/>
 <path d="M676 217l40-40 31 28-24-10-11 8-6-7Z" fill="#effffb"/>
 <path d="M23 323q89-71 173-65t180 50l123-10 128 1q54-16 139-43v73" fill="url(#greenhaze)"/>
 <path d="M225 191h489l-11-6m11 6-11 6M460 313V35l-6 11m6-11 6 11" fill="none" stroke="#568c94" stroke-width="1.8" stroke-dasharray="5 3" stroke-linejoin="round"/>
 <g fill="${ink}" font-family="Georgia,serif" font-style="italic" font-weight="600" font-size="21"><text x="723" y="187">x</text><text x="441" y="36">y</text><text x="437" y="217">O</text><text x="268" y="223">F₁</text><text x="628" y="223">F₂</text></g>
 <ellipse cx="460" cy="191" rx="198" ry="87" fill="#f2fffa" fill-opacity=".3" stroke="#1f5375" stroke-width="3.4"/>
 <path id="thread" stroke="#e9642e" stroke-width="3" fill="none" stroke-linejoin="round" d="M${460-c} 191L460 104 638 191"/>
 ${[-1,1].map(side=>`<g transform="translate(${460+side*c} 191)" stroke="${ink}" stroke-width="2"><ellipse rx="10" ry="4" fill="#6ea9ab" stroke="none"/><path d="M0 1v-13" stroke-width="3.6"/><circle cy="-12" r="9" fill="#ff8651"/><path d="M-5-14Q-5-18 0-17" stroke="white" fill="none" stroke-linecap="round"/></g>`).join('')}
 <g id="ovalTracker" transform="translate(460 104)">
 <circle r="5" fill="#fa7434" stroke="${ink}" stroke-width="2"/>
 <g transform="rotate(32)" stroke="${ink}" stroke-linejoin="round" stroke-linecap="round" stroke-width="2.7">
 <path d="M0 0L-11-25V-108Q-11-113 0-113Q11-113 11-108V-25Z" fill="#ffd25d"/>
 <path d="M4-24V-88H11V-25L0 0Z" fill="#ee9634" stroke="none"/>
 <path d="M0 0L-11-25l6 3 5-3 4 3 7-3Z" fill="#ffe2b5"/>
 <path d="M0 0l-3-7h6Z" fill="${ink}"/><path d="M-5-29v-58" stroke="#fff2bd" stroke-width="3.7"/><path d="M-11-96v-11q0-6 11-6t11 6v11Z" fill="#fc875b"/><rect x="-12" y="-97" width="24" height="10" rx="2" fill="#e9f5ff"/></g>
 </g>
 <g transform="translate(79 222)" stroke="${ink}" stroke-width="2.8" stroke-linejoin="round">
 <path d="M0 52 21 36 165 42 145 59Z" fill="#e3f5f2"/><path d="M0 52l145 7v25L1 77Z" fill="#ff9252"/><path d="M145 59l20-17v22l-20 20Z" fill="#e76a35"/>
 ${seq(13,i=>line(9+i*10.5,54+i*.48,9+i*10.5,54+i*.48+(i%4?7:14),ink,1.7))}
 </g>
 <g transform="translate(112 81)scale(1.08)" stroke="${ink}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round">
 <path d="M15 75h30v70H7Q-9 130-4 93Z" fill="#85b1c6"/>
 <path d="M21 118L9 159l26 6 15-32 11 26 24-9-15-39Z" fill="white"/>
 <path d="M24 132l16 1-9 23-17-5M56 136l15-11 9 24-14 6" fill="#c3d9ef" stroke="none"/>
 <path d="M10 144l29 5-3 10-28-5ZM60 148l21-9 5 11-24 9Z" fill="#ff8452"/>
 <path d="M8 155l28 4 6 5q5 9-2 11H4q-4-9 4-20ZM62 159l24-10 8 11q12 1 11 14H66Z" fill="#fff"/>
 <path d="M6 169l35 1M67 169h35" fill="none"/>
 <path d="M22 67h49q22 14 28 33l-13 9-11-8-1 24q-18 8-54-2l-1-30Z" fill="#fdfefe"/>
 <path d="M22 88l15 10-3 13 40 5-1 9q-23 8-53-3Z" fill="#c9deef" stroke="none"/>
 <path d="M20 116q28 9 55 3l-1 8q-24 9-54-3Z" fill="#548bb0"/>
 <rect x="46" y="91" width="24" height="17" rx="4" fill="#e9f8ff" stroke-width="2"/><path d="M52 96h8" stroke="#ef7131"/>
 <path d="M16 79Q-10 93-8 114l16 4 12-10 10-17" fill="#fff"/>
 <path d="M-8 104l24 6-2 10-24-4Z" fill="#ff8452"/>
 <path d="M-8 114q-9 12 3 17 10 4 17-8l-1-4Z" fill="white"/>
 <path d="M82 95l16-6 8 12-14 11Z" fill="#ff8452"/>
 <path d="M96 88q1-11 9-5l9-12q7-5 9 0l-7 14q12 1 0 10l-12 6Z" fill="#fff"/>
 ${helmet(-3,-3,1,-6)}
 </g>
 <path d="M26 309q48-10 88 2t99 9l101-6 60-6q133-11 222-2t176-14v36H23Z" fill="url(#greenhaze)"/>
 ${twinkle(73,169,7)}${twinkle(271,71,6)}${twinkle(512,46,4)}${twinkle(707,133,6)}${twinkle(338,286,5,'#fff')}
 </svg>`
}
function advanceMath(time){
 const theta=(time%13000)*tau/13000-1.54,x=460+198*cs(theta),y=191+87*sn(theta),c=Math.sqrt(198**2-87**2);
 document.querySelector('#ovalTracker')?.setAttribute('transform',`translate(${x} ${y})`);
 document.querySelector('#thread')?.setAttribute('d',`M${460-c} 191L${x} ${y}L${460+c} 191`)
}

// 数学视图与物理视图共用绘图、时间轴、记录和回放接口。
const physicsLabs=labs,mathLabs={};labs=mathLabs;
const mFrame=(svg,values)=>frame(svg,values,5,'演示');
const M=(id,name,area,lesson,desc,tryIt,why,params,run)=>simDef(id,name,area,lesson,desc,tryIt,why,params,run);
const mx=(label,min,max,step,val,unit='')=>[label,unit,min,max,step,val];
const Mgray='#96abc4',Mviolet='#735ab4';
const mBar=(x,y,w,h,color=ice)=>rect(x,y,Math.max(0,w),Math.max(0,h),color,'none',2);
const mCaption=(t,y=277)=>txt(305,y,t,navy,15);
const mStamp=(k,total,u)=>Math.min(total,Math.floor((total-k+1)*u)+k);
const mN=(n,d=3)=>num(n,d);
function mAxes(xmin,xmax,ymin,ymax,left=48,top=26,width=512,height=216){
 const X=x=>left+width*(x-xmin)/(xmax-xmin),Y=y=>top+height*(ymax-y)/(ymax-ymin);
 const x0=X(Math.min(xmax,Math.max(xmin,0))),y0=Y(Math.min(ymax,Math.max(ymin,0)));
 let ax='';
 const step=n=>{let s=10**Math.floor(Math.log10(n));return (n/s>6?2:n/s>3?1:n/s>1.5?.5:.25)*s};
 const dx=step((xmax-xmin)/3),dy=step((ymax-ymin)/2);
 for(let x=Math.ceil(xmin/dx)*dx;x<=xmax+.00001;x+=dx){
  if(Math.abs(x)<.00001)continue;
  ax+=line(X(x),top,X(x),top+height,'#cbdcef',1,'3 4')+txt(X(x),y0+16,mN(x,2),'#516783',11)
 }
 for(let y=Math.ceil(ymin/dy)*dy;y<=ymax+.00001;y+=dy){
  if(Math.abs(y)<.00001)continue;
  ax+=line(left,Y(y),left+width,Y(y),'#cbdcef',1,'3 4')+txt(x0-6,Y(y)+4,mN(y,2),'#516783',11,'end')
 }
 ax+=arr(left,y0,left+width+10,y0,navy,1.6)+arr(x0,top+height,x0,top-10,navy,1.6)+txt(left+width+22,y0+5,'x')+txt(x0+12,top-7,'y')+txt(x0-9,y0+15,'0','#516783',11);
 function curve(fn,color=ice,from=xmin,to=xmax,dash=''){
  let d='',pen=false;for(let j=0;j<=168;j++){let v=from+(to-from)*j/168,z=fn(v);
   if(!Number.isFinite(z)||z>ymax+4*(ymax-ymin)||z<ymin-4*(ymax-ymin)){pen=false;continue}
   d+=(pen?'L':'M')+num(X(v),2)+' '+num(Y(z),2);pen=true
  }
  return d?pathD(d,color,2.85,'none',dash):''
 }
 const draw=s=>ax+`<svg x="${left-3}" y="${top-3}" width="${width+6}" height="${height+6}" viewBox="${left-3} ${top-3} ${width+6} ${height+6}" overflow="hidden">${s}</svg>`;
 const pt=(x,y,c=fire,r=5.2)=>dot(X(x),Y(y),r,c,'white',1.4);
 const seg=(a,b,c,d,color=navy,w=2,dash='')=>line(X(a),Y(b),X(c),Y(d),color,w,dash);
 const vector=(a,b,c,d,color=navy)=>arr(X(a),Y(b),X(c),Y(d),color,3.3);
 const follow=(x,y)=>seg(x,0,x,y,fire,1.4,'4 3')+seg(0,y,x,y,fire,1.4,'4 3')+pt(x,y);
 return {X,Y,ax,curve,draw,pt,seg,vector,follow}
}
function mSide(title,rows){
 return txt(482,64,title,navy,18)+rows.map(([k,v,c],i)=>txt(482,99+i*46,k,'#60758b',13)+txt(482,120+i*46,v,c||navy,17)).join('')
}
function mSeries(values,n,labels,colors=[],base=218,top=42,cap=0){
 const high=Math.max(...values,cap,.00001),low=Math.min(0,...values),y=v=>base-(v-low)*(base-top)/(high-low),w=510/values.length;
 return line(44,y(0),566,y(0),navy,1.5)+values.map((v,i)=>{
  let x=50+w*(i+.5),color=colors[i]||ice,h=Math.abs(y(v)-y(0));
  return (i<n?mBar(x-w*.35,Math.min(y(v),y(0)),w*.7,h,color)+txt(x,y(v)+(v>=0?-7:16),mN(v,3),navy,values.length>10?10:13):'')+txt(x,248,labels?.[i]??i+1,navy,13)
 }).join('')
}
const choose=(n,r)=>{if(r<0||r>n)return 0;let v=1;for(let j=1;j<=r;j++)v=v*(n-j+1)/j;return Math.round(v)};
const times=(n,f)=>Array.from({length:n},(_,i)=>f(i));
M('venn','两集合的交与并',0,'operations','左圈是 A，右圈是 B。用相同大小的点表示元素，圈的面积不代表数量，逐个点数观察重叠。','只增加交集元素，两集合个数之和与并集个数各增加多少？','每多一个共同元素，两个集合的个数之和增加2，并集只增加1。按容斥原理要减去交集重复计入的一次。',[mx('只在 A',0,8,1,5),mx('同时属于两者',0,8,1,3),mx('只在 B',0,8,1,4)],([a,b,c],u)=>{
 let n=a+b+c,k=Math.floor(u*n),dots='';
 for(let j=0;j<k;j++){
  let m=j<a?j:j<a+b?j-a:j-a-b,idx=j<a?0:j<a+b?1:2;
  dots+=dot([195,305,415][idx]+(m%2-.5)*23,96+Math.floor(m/2)*26,6.4,[ice,fire,sea][idx],'white',1)
 }
 const ring=(x,color)=>`<circle cx="${x}" cy="137" r="109" fill="${color}" fill-opacity=".12" stroke="${color}" stroke-width="2.5"/>`;
 return mFrame(ring(244,ice)+ring(366,sea)+txt(182,68,'A',ice,20)+txt(429,68,'B',sea,20)+dots+mCaption('已放入 '+k+' / '+n+' 个元素，橙色是共同部分'),[['A 中元素',a+b+' 个'],['B 中元素',b+c+' 个'],['交集',b+' 个'],['并集',n+' 个']])
});
M('logic','充分条件的反例',0,'condition','让 p 为 x＞a，q 为 x＞b。蓝、绿两段分别表示满足两个条件的数，移动点给出具体取值。','把 a 设为3、b 设为1。让标记停在2，两种推断都成立吗？','x=2 满足 q 却不满足 p，可以否定 q 推出 p。一般地，a≥b 时 p 可以推出 q，两阈值相等时互相推出。',[mx('阈值 a',-4,4,1,3),mx('阈值 b',-4,4,1,1)],([a,b],u)=>{
 let X=x=>322+x*41,t=mN(-5+10*u,1),x=Number(t);
 const row=(s,y,k,col)=>txt(58,y+5,s,col)+line(105,y,548,y,'#afc3dd')+arr(X(k),y,555,y,col,4)+dot(X(k),y,6,'white',col,2.4)+txt(X(k),y-14,k,col,16);
 return mFrame(row('p',83,a,ice)+row('q',152,b,sea)+line(X(t),37,X(t),218,fire,2,'5 4')+seq(11,i=>txt(X(i-5),238,i-5,navy,13))+dot(X(t),212,6,fire)+txt(X(t),27,'x = '+t,fire)+mCaption(a===b?'p 与 q 互为充要条件':a>b?'p 是 q 的充分不必要条件':'p 是 q 的必要不充分条件'),[['当前 p',x>a?'真':'假'],['当前 q',x>b?'真':'假'],['p 能否推出 q',a>=b?'能':'不能']])
});
M('numberline','区间交集与端点',0,'absineq','蓝色表示 x＞a，绿色表示 x≤b。橙色部分同时满足两个条件。注意空心点和实心点。','让两个端点恰好重合，交集是否还含一个实数？','不含。x＞a 排除了等号，即使另一个条件允许，也没有同时满足的点。',[mx('左端点 a',-5,5,1,-2),mx('右端点 b',-5,5,1,3)],([a,b],u)=>{
 let x=-6+u*12,X=t=>305+t*41,A=X(a),B=X(b);
 return mFrame(arr(37,151,573,151)+seq(13,i=>line(X(i-6),147,X(i-6),155)+txt(X(i-6),174,i-6,navy,13))+arr(A,85,568,85,ice,4)+dot(A,85,6,'white',ice,3)+arr(B,216,40,216,sea,4)+dot(B,216,6,sea)+
 (b>a?line(A,151,B,151,fire,5)+dot(A,151,6,'white',fire,2)+dot(B,151,6,fire):'')+line(X(x),60,X(x),229,navy,1.4,'4 5')+txt(305,33,'x ＞ '+a+'  且  x ≤ '+b)+mCaption('交集  '+(a<b?'('+a+', '+b+']':'空集')),[['当前 x',mN(x,1)],['同时满足',x>a&&x<=b?'是':'否'],['区间长度',Math.max(0,b-a)]])
});
M('mapping','复合函数的两步映射',1,'mapping','观察整数依次经过 g(x)=x+a 与 f(t)=t²。蓝线追踪每个输入，橙线表示当前一步。','将 a 设为0。为什么两个不同输入可以得到同一结果？','一个输入只能对应一个输出，但多个输入可以对应同一个输出。先平移再平方也可能把两个不同输入映到同一个值。',[mx('平移量 a',-3,3,1,1)],([a],u)=>{
 let k=mStamp(0,4,u),v=times(5,i=>i-2+a),out=[...new Set(v.map(x=>x*x))].sort((x,y)=>x-y),Y=i=>65+45*i,y=i=>Y(out.indexOf(v[i]**2));
 let head=txt(93,29,'输入 x')+txt(305,29,'t = x + a')+txt(517,29,'输出 t²');
 return mFrame(head+seq(5,i=>arr(123,Y(i),274,Y(i),i===k?fire:Mgray,2)+arr(335,Y(i),487,y(i),k===i?fire:Mgray,2))+seq(5,i=>rect(64,Y(i)-16,58,32,i===k?'#ffdbb9':'white',ice)+txt(93,Y(i)+5,i-2)+rect(277,Y(i)-16,56,32,i===k?'#ffdbb9':'white',ice)+txt(305,Y(i)+5,v[i]))+out.map((n,i)=>rect(489,Y(i)-16,56,32,n===v[k]**2?'#ffe3c8':'white',sea)+txt(517,Y(i)+5,n)).join(''),[['输入',k-2],['中间值',v[k]],['最终输出',v[k]**2],['不同输出',out.length+' 个']])
});
M('areaopt','周长固定时的最大面积',0,'amgm','把一条绳围成矩形。左边显示长宽变化，右边显示面积随宽度变化，虚线标出对称轴。','周长固定为20，在哪一刻面积最大？能用基本不等式证明吗？','两边之和固定，乘积在两边相等时最大。等号对应正方形。端点处矩形退化，面积为零。',[mx('周长 P',8,40,2,20)],([p],u)=>{
 let a=p*u/2,b=p/2-a,k=10,fx=t=>p*p*t*(1-t)/4;
 return mFrame(rect(148-a*k/2,140-b*k/2,a*k,b*k,'#8ce0c8',sea,1)+txt(148,266,'宽 '+mN(a,1)+' × 长 '+mN(b,1),sea,16)+plot(330,59,216,154,fx,u,'宽','面积',0,p*p/16,ice)+line(438,59,438,213,Mgray,1.5,'5 5')+txt(438,248,'P/4 = '+p/4,navy,14),[['矩形宽',mN(a,2)],['矩形长',mN(b,2)],['面积',mN(a*b,2)],['最大面积',p*p/16]])
});
M('quad','抛物线与方程的根',1,'roots','移动顶点或改变开口，观察 y=a(x−h)²+k 与横轴的位置。橙点表示实根。','当顶点恰好落在横轴上时，方程有多少个不同的实根？','k=0 时只有重根 h。若 −k/a 为正则有两个实根，为负就没有实根。函数大于零的部分在横轴上方。',[mx('开口系数 a',-3,3,1,1),mx('顶点横坐标 h',-3,3,.5,0),mx('顶点纵坐标 k',-4,4,.5,-2)],([a,h,k],u)=>{
 let g=mAxes(-6,6,-5,6),f=x=>a*(x-h)**2+k,x=h+(u*2-1)*Math.min(2.6,Math.sqrt(4/(Math.abs(a)||1))),z=a?-k/a:null,r=z===null?[]:z>0?[h-Math.sqrt(z),h+Math.sqrt(z)]:z===0?[h]:[];
 let ans=a?(r.length?r.map(v=>mN(v,2)).join('，'):'无实根'):k===0?'所有实数':'无实根';
 return mFrame(g.draw(g.curve(f)+(a?g.seg(h,-5,h,6,Mgray,1.6,'4 5')+g.pt(h,k,sea):'')+g.follow(x,f(x))+r.map(n=>g.pt(n,0,fire,6)).join(''))+mCaption(a?'顶点 ('+h+', '+k+')   ·   对称轴 x = '+h:'a = 0，图像变为常数函数'),[['开口',a>0?'向上':a<0?'向下':'无'],['实根',ans],['当前 x',mN(x,2)],['当前 y',mN(f(x),2)]])
});
M('piece','绝对值图像的翻折',1,'piece','蓝色虚线为 y=x²−a。将横轴下方的部分向上翻折，得到 y=｜x²−a｜。进度条记录翻折过程。','令 a 为正。与水平线 y=b 相交时，什么条件下有四个不同交点？','当 0＜b＜a 时，x²=a+b 与 x²=a−b 各给两个不同实根。中间帧只展示作图步骤，读数按最终图像计算。',[mx('参数 a',0,5,.5,4),mx('水平线 b',0,6,.5,2)],([a,b],u)=>{
 let g=mAxes(-4.5,4.5,-5.5,7),f=x=>x*x-a,r=[...new Set([a+b,a-b].filter(z=>z>=0).flatMap(n=>[-Math.sqrt(n),Math.sqrt(n)]))];
 return mFrame(g.draw(g.curve(f,Mgray,-4,4,'5 5')+g.curve(x=>Math.max(f(x),0)+Math.min(f(x),0)*(1-2*u))+g.seg(-4.5,b,4.5,b,sea,2)+(u>.96?r.map(x=>g.pt(x,b)).join(''):''))+mCaption('水平线 y = '+b+'   ·   拖到末尾查看交点'),[['最终交点数',r.length+' 个'],['中央高度',a],['翻折进度',num(u*100,0)+'%']])
});
M('slope','斜率与单调性',1,'mono','在 y=(x−a)² 上固定一个点，让另一个点从左向右移动。观察割线斜率正负与两点的高低。','当两个不同横坐标关于对称轴对称时，割线斜率是多少？','两点函数值相等，割线水平。斜率 x₁+x₂−2a。两点重合时给出切线斜率作为极限。',[mx('对称轴 a',-1,1,.5,0),mx('固定横坐标',-2,2,.5,-1)],([a,b],u)=>{
 let x=-2+4*u,k=x+b-2*a,g=mAxes(-3.5,3.5,-1.5,10),f=z=>(z-a)**2;
 return mFrame(g.draw(g.curve(f)+g.curve(z=>f(b)+k*(z-b),sea)+g.pt(x,f(x))+g.pt(b,f(b),navy))+mCaption('绿色为割线，蓝色为原函数'),[['固定点 x₁',b],['移动点 x₂',mN(x,2)],['斜率',mN(k,2)]])
});
M('symmetry','函数的对称性',1,'parity','橙点与绿点的横坐标互为相反数。切换奇函数、偶函数和其他函数，观察纵坐标。','两点连线的中点总在原点，说明函数有什么性质？','定义域关于原点对称时，若所有这样的中点都为原点，就有 f(−x)=−f(x)，函数为奇函数。',[mx('类型 1奇 2偶 3其他',1,3,1,1)],([k],u)=>{
 let g=mAxes(-3.5,3.5,-4,5),x=3*u,f=[null,z=>z**3/8,z=>z*z/3,z=>z*.65+1][k];
 return mFrame(g.draw(g.curve(f)+g.seg(x,f(x),-x,f(-x),Mviolet,1.7,'4 4')+g.pt(x,f(x))+g.pt(-x,f(-x),sea))+mCaption(['','y = x³/8','y = x²/3','y = 0.65x + 1'][k]),[['x',mN(x)],['f(x)',mN(f(x))],['f(−x)',mN(f(-x))],['两值之和',mN(f(x)+f(-x))]])
});
M('shift','平移与伸缩变换',1,'transform','原图为 y=｜x｜。将点 (t,｜t｜) 移动到 (h+t/ω, A｜t｜+k)，虚线连接两个对应点。','增大 ω，图像是横向变宽还是变窄？令 A 为负数又怎样？','横向坐标相对 h 的偏移缩小为 1/ω。A 变负会使图像相对中线 y=k 上下翻折。',[mx('水平平移 h',-2,2,.5,1),mx('竖直平移 k',-2,2,.5,-1),mx('放缩系数 ω',.5,3,.5,2),mx('纵向系数 A',-2,2,.5,1)],([h,k,w,a],u)=>{
 let g=mAxes(-6,6,-6,6),t=4*u-2,x=h+t/w,y=a*Math.abs(t)+k;
 return mFrame(g.draw(g.curve(Math.abs,Mgray,-6,6,'5 4')+g.curve(z=>a*Math.abs(w*(z-h))+k)+g.seg(t,Math.abs(t),x,y,sea,1.6,'4 4')+g.pt(t,Math.abs(t),navy)+g.pt(x,y))+mCaption('新图像 y = A｜ω(x−h)｜+ k'),[['原横坐标',mN(t)],['新横坐标',mN(x)],['新纵坐标',mN(y)]])
});
M('power','幂函数族',1,'powers','对照 y=x、x²、x³、√x 和 1/x。灰色虚线为 y=x，橙点追踪正半轴。','在 0＜x＜1 时，x² 与 √x 哪个更大？负半轴上这两个函数都有意义吗？','0＜x＜1 时指数越大，幂越小。实数范围内负数无法取算术平方根。1/x 的两支不能跨越 x=0 相连。',[mx('函数编号',1,5,1,2)],([k],u)=>{
 const f=[null,x=>x,x=>x*x,x=>x**3,Math.sqrt,x=>1/x][k],g=mAxes(-3,3,-5,5),x=.23+1.42*u;
 return mFrame(g.draw(g.curve(z=>z,Mgray,-3,3,'4 5')+(k===5?g.curve(f,ice,-3,-.12)+g.curve(f,ice,.12,3):g.curve(f))+g.pt(1,1,sea)+g.follow(x,f(x)))+mCaption('y = '+['','x','x²','x³','√x','1/x'][k]+'    ·    共同点 (1, 1)'),[['正数 x',mN(x,2)],['函数值',mN(f(x))],['负半轴有定义',k===4?'否':'是']])
});
M('exponential','指数增长与衰减',1,'exp','蓝色曲线为 y=aˣ。橙点每向右走一个单位，纵坐标都乘同一个数 a。','依次尝试 a=2、1、0.5，观察三条曲线的共同点和变化趋势。','a＞1 递增，0＜a＜1 递减。a=1 时为常数函数，通常不列入指数函数。',[mx('底数 a',.25,3,.25,2)],([a],u)=>{
 let x=u*3-1.5,g=mAxes(-3,3,-1,9),f=t=>a**t;
 return mFrame(g.draw(g.curve(f)+g.pt(0,1,sea)+g.follow(x,f(x)))+mCaption('y = '+a+'ˣ    ·    '+(a>1?'递增':a<1?'递减':'常数函数')),[['x',mN(x,2)],['a 的 x 次幂',mN(f(x))],['f(x+1) / f(x)',a]])
});
M('log','互为反函数的图像',1,'logfun','蓝色是指数函数，绿色是同底的对数函数，虚线 y=x 是对称轴。','让两个点随进度一起移动。哪个坐标被交换了？','指数图上 (x,aˣ) 对应对数图上 (aˣ,x)。指数函数值总为正，正好解释了对数函数的定义域。',[mx('底数序号',1,4,1,3)],([v],u)=>{
 let a=[0,.5,.75,2,3][v],g=mAxes(-2,5,-2,5,177,32,213,213),x=-1.6+3*u,y=a**x;
 return mFrame(g.draw(g.curve(t=>t,Mgray,-2,5,'5 4')+g.curve(t=>a**t)+g.curve(t=>Math.log(t)/Math.log(a),sea,.002,5)+g.seg(x,y,y,x,Mviolet,1.7,'4 4')+g.pt(x,y)+g.pt(y,x,Mviolet))+txt(82,105,'y = '+a+'ˣ',ice)+txt(486,147,'y = logₐx',sea)+mCaption('底数 a = '+a),[['指数图上的点','('+mN(x,2)+', '+mN(y,2)+')'],['对数图上的点','('+mN(y,2)+', '+mN(x,2)+')']])
});
M('bisect','二分法逼近平方根',1,'zero','用函数 f(x)=x²−a，在 [0,4] 内寻找零点。下方每步把区间重新放大到整条数轴。','将进度向右拖一格一格看，f(中点) 为正时下一步保留哪半段？','在非负区间上函数递增。若中点函数值大于0，就保留左半段。若恰为0，直接得到根并停止。',[mx('被开方数 a',1,15,1,2),mx('最多二分次数',2,12,1,8)],([a,n],u)=>{
 let l=0,r=4,k=0;for(;k<Math.floor(n*u)&&r>l;k++){
 let mid=(l+r)/2;if(mid*mid>=a)r=mid;if(mid*mid<=a)l=mid
 }
 let m=(l+r)/2,g=mAxes(0,4,-a,16-a,57,24,470,131),root=Math.sqrt(a);
 return mFrame(g.draw(g.curve(x=>x*x-a)+g.pt(root,0,sea)+g.pt(m,m*m-a))+line(65,215,545,215,navy)+line(l===r?305:65,215,305,215,m*m>=a?fire:Mgray,5)+line(305,215,r===l?305:545,215,m*m<a?fire:Mgray,5)+dot(305,215,6,fire)+txt(65,239,mN(l,6),navy,14)+txt(545,239,mN(r,6),navy,14)+txt(305,239,'中点 '+mN(m,6),fire,14)+mCaption('已二分 '+k+' 次 · '+(l===r?'已命中零点':m*m>a?'接下来保留左半段':m*m<a?'接下来保留右半段':'中点命中零点')),[['中点估计',mN(m,6)],['区间宽度',mN(r-l,6)],['绝对误差',mN(Math.abs(m-root),6)]])
});
M('growth','等差增长和等比增长',1,'growth','相同初值下，蓝色每期固定增加 d，绿色每期按比例增长 r。都只在整数期结算。','如果起初蓝线领先，绿线后面有机会反超吗？','固定比例增长时，每期增量随基数增大。正增长率的指数序列最终超过给定的线性增长，但显示的十期内未必反超。',[mx('初值',5,30,5,10),mx('每期增加 d',1,10,1,3),mx('每期增长 r',-10,40,5,15,'%')],([a,d,r],u)=>{
 let l=n=>a+n*d,g=n=>a*(1+r/100)**n,k=mStamp(0,10,u),h=Math.max(l(10),g(10)),y=v=>229-183*v/h,x=n=>54+n*50;
 return mFrame(line(42,229,573,229)+seq(11,i=>txt(x(i),248,i,navy,13))+
 [[l,ice],[g,sea]].map(([f,c])=>seq(k+1,i=>(i?line(x(i-1),y(f(i-1)),x(i),y(f(i)),c,2):'')+dot(x(i),y(f(i)),4.4,c,'white',1))).join('')+txt(167,23,'● 每期增加 '+d,ice)+txt(414,23,'● 每期增长 '+r+'%',sea)+mCaption('期数 n'),[['当前期数',k],['等差数列',mN(l(k),2)],['等比数列',mN(g(k),2)],['本期差值',mN(g(k)-l(k),2)]])
});
M('unit','单位圆与正余弦',2,'unitcircle','横轴上的绿色投影代表余弦，纵轴上的橙色投影代表正弦。角度从 x 轴正方向量起。','比较 30° 和 150°，观察两点的横纵坐标和正切符号。','互补角正弦相等、余弦互为相反数。横坐标等于0时，正切没有定义。',[mx('旋转终点',-360,720,15,360,'°')],([d],u)=>{
 let a=radians(d*u),x=180+105*cs(a),y=143-105*sn(a);
 return mFrame(dot(180,143,105,'none',ice,2.5)+arr(51,143,310,143)+arr(180,271,180,14)+line(180,143,x,143,sea,5)+line(x,143,x,y,fire,4)+line(180,y,x,y,Mgray,1.3,'4 5')+line(180,143,x,y,navy,2.5)+dot(x,y,6.3,fire)+txt(322,148,'x')+txt(195,23,'y')+
 mSide('α = '+mN(d*u,1)+'°',[['横坐标 cos α',mN(cs(a)),sea],['纵坐标 sin α',mN(sn(a)),fire],['弧度',mN(a/pi,3)+' π']]),[['sin α',mN(sn(a))],['cos α',mN(cs(a))],['tan α',Math.abs(cs(a))<1e-8?'无定义':mN(Math.tan(a))],['平方和',1]])
});
M('sine','正弦曲线的振幅与周期',2,'wave','观察 y=A sin(ωx+φ)。灰色虚线为 sin x，橙点从0到 2π 扫过一遍。','把 ω 从1调到2，一个固定的横轴区间内多出几个周期？','当 ω 加倍时，周期减半。相位 φ 决定起始位置，振幅由 A 的绝对值决定。',[mx('振幅 A',.5,3,.5,2),mx('角频率 ω',.5,4,.5,1),mx('初相位 φ',-180,180,15,30,'°')],([A,w,d],u)=>{
 let g=mAxes(0,2,-3.5,3.5),x=2*u,f=t=>A*sn(w*t*pi+radians(d));
 return mFrame(g.draw(g.curve(t=>sn(t*pi),Mgray,0,2,'4 4')+g.curve(f)+g.follow(x,f(x)))+mCaption('横坐标单位 π　·　虚线为标准正弦曲线'),[['x',mN(x,2)+' π'],['函数值',mN(f(x))],['周期',mN(2/w)+' π'],['水平相移',mN(-d/(180*w))+' π']])
});
M('wheel','摩天轮与周期建模',2,'periodic','从最低点出发，轮轴离地 35 m。右图横轴为时间，纵轴为离地高度。','改变半径并保持周期不变，什么时候第一次达到轮轴高度？','出发后四分之一圈到达轮轴高度。时间取决于周期，半径只改变高度范围。',[mx('轮半径',10,30,5,25,'m'),mx('一圈用时',4,20,2,12,'min')],([r,t],u)=>{
 let center=230-35*3,R=3*r,x=a=>150+R*sn(a),y=a=>center+R*cs(a),p=tau*u,F=z=>35-r*cs(tau*z);
 return mFrame(pathD(`M92 230L150 ${center}L205 230Z`,navy,3,'#ccdbf4')+dot(150,center,R,'none',ice,3)+seq(10,i=>{let a=p+i*tau/10;return line(150,center,x(a),y(a),ice,1.6)+rect(x(a)-9,y(a)-5,18,12,i? 'white':fire,navy,3,1.6)})+dot(150,center,5,navy)+line(32,232,262,232)+line(x(p),y(p),340+204*u,y(p),fire,1.3,'3 5')+plot(340,20,204,210,F,u,'t','',0,70,sea)+mCaption('最高 '+(35+r)+' m　·　最低 '+(35-r)+' m'),[['用时',num(u*t)+' min'],['当前高度',num(F(u))+' m'],['首次到中线',t/4+' min']])
});
M('vectors','向量合成与分点',2,'vector','从共同起点画出 a=(3,1)、b=(−1,3)。橙色为 a+λb，移动点把两向量首尾接起来。','让 λ 在0与1之间变化，观察第二个向量的终点经过哪条线段。','起点在 a 的终点，方向由 b 决定，0≤λ≤1 时沿线段移动。λ 为负时沿相反方向延长。',[mx('倍数 λ',-1.5,1.5,.25,1)],([r],u)=>{
 let v=r*u,x=3-v,y=1+3*v,g=mAxes(-7,7,-5,6,170,29,273,214.5);
 return mFrame(g.draw(g.vector(0,0,3,1,ice)+g.vector(0,0,-1,3,sea)+g.vector(3,1,x,y,sea)+g.vector(0,0,x,y,fire)+g.pt(x,y))+txt(77,100,'a = (3, 1)',ice)+txt(77,134,'b = (−1, 3)',sea)+txt(512,135,'a + λb',fire)+mCaption('从 0 逐渐变化到设定的 λ'),[['当前 λ',mN(v)],['横坐标',mN(x)],['纵坐标',mN(y)],['合向量模',mN(Math.hypot(x,y))]])
});
M('dot','向量投影与数量积',2,'dotproduct','蓝色向量固定沿横轴正向，橙色向量旋转。绿色有向线段表示橙色向量在横轴的投影。','夹角从锐角转为钝角，数量积为什么变号？','投影数量由正经过零变为负。数量积等于蓝色向量的长度乘橙色向量在它方向的投影数量。',[mx('长度 a',1,5,.5,4),mx('长度 b',1,5,.5,3),mx('最终夹角',0,180,15,150,'°')],([a,b,d],u)=>{
 let x=b*cs(radians(d*u)),y=b*sn(radians(d*u)),X=300+x*38,Y=230-y*38;
 return mFrame(line(63,230,551,230,Mgray)+line(X,Y,X,230,Mgray,1.8,'6 4')+arr(300,230,300+38*a,230,ice,4)+arr(300,230,X,Y,fire,4)+arr(300,246,X,246,sea,4)+dot(300,230,4,navy)+txt(305,24,'夹角 '+mN(d*u,1)+'°')+mCaption('有向投影 '+mN(x)),[['水平投影',mN(x)],['数量积',mN(a*x)],['夹角余弦',mN(cs(radians(d*u)))]])
});
M('triangle','解三角形与面积',2,'cosine','固定一边在水平线上，用两边及其夹角确定第三个顶点。虚线显示高和底边的延长部分。','两边相同，夹角从 60° 变为 120°，面积和第三边怎样变化？','这两个角的正弦相同，面积相同。余弦分别为正、负，由余弦定理可知钝角所对的边更长。',[mx('第一边',2,8,.5,5),mx('第二边',2,8,.5,6),mx('结束夹角',20,160,5,120,'°')],([a,b,d],u)=>{
 let theta=10+(d-10)*u,x=284+24*b*cs(radians(theta)),y=231-24*b*sn(radians(theta)),c=Math.sqrt(a*a+b*b-2*a*(x-284)/24);
 return mFrame(line(53,231,557,231,Mgray,1.4,'4 5')+pathD(`M284 231H${284+24*a}L${x} ${y}Z`,ice,2.8,'#7fbde736')+line(x,y,x,231,sea,2.2,'4 4')+dot(x,y,5,fire)+txt(280,255,'A')+txt(284+24*a,255,'B')+txt(x,y-14,'C')+txt(101,37,'∠A = '+mN(theta,1)+'°'),[['第三边',mN(c)],['高',mN((231-y)/24)],['面积',mN(a*(231-y)/48)]])
});
M('complex','复平面上的旋转',0,'complexgeo','将复数 z 乘以 cosθ+i sinθ。原来位置为蓝点，旋转后为橙点。进度拖至末端可看最终位置。','取 z=2+3i，旋转90°。新的实部和虚部是什么？','乘以 i 等价于绕原点逆时针转90°，坐标变为 (−3,2)。旋转保持模不变。',[mx('实部 a',-4,4,1,2),mx('虚部 b',-4,4,1,3),mx('旋转角',-360,360,15,90,'°')],([a,b,d],u)=>{
 let θ=radians(d*u),x=a*cs(θ)-b*sn(θ),y=a*sn(θ)+b*cs(θ),g=mAxes(-6,6,-6,6,86,32,216,216);
 return mFrame(g.draw(dot(g.X(0),g.Y(0),Math.hypot(a,b)*18,'none',Mgray,1.5)+g.vector(0,0,a,b,ice)+g.vector(0,0,x,y,fire)+g.pt(a,b,ice)+g.pt(x,y))+mSide('复数乘法',[['初始复数',a+(b<0?'':' + ')+b+'i',ice],['当前辐角增量',mN(d*u,1)+'°',fire],['原点距离',mN(Math.hypot(a,b)),sea]]),[['旋转后实部',mN(x)],['旋转后虚部',mN(y)],['模',mN(Math.hypot(a,b))]])
});
function mProject(u,tilt,size,cx=222,cy=145){
 let t=tau*u+.57,a=radians(tilt);
 return ([x,y,z])=>[cx+size*(x*cs(t)-y*sn(t)),cy+size*((x*sn(t)+y*cs(t))*sn(a)-z*cs(a))]
}
const mSeg=(p,a,b,col=navy,w=2,d='')=>line(...p(a),...p(b),col,w,d);
const mArrow=(p,a,b,col=navy)=>arr(...p(a),...p(b),col,3);
const mPoly=(p,points,col,stroke='none')=>pathD('M'+points.map(q=>p(q).join(' ')).join('L')+'Z',stroke,1.5,col);
const mTilt=mx('观察仰角',10,70,5,25,'°');
M('cube','旋转正方体与投影',3,'spaceangle','正方体边长为 a。橙色是体对角线，绿色是它在底面上的射影，蓝色标出底面。拖动进度可改变视角。','从不同方向看，屏幕上的夹角会变化。真实的线面角会变吗？','立体图形只旋转，棱长与对角线比例保持不变。线面角正弦恒为 1/√3，不能从投影图上直接量角。',[mTilt,mx('棱长 a',1,6,.5,2)],([h,a],u)=>{
 let p=mProject(u,h,64),v=times(8,k=>[k&1?1:-1,k&2?1:-1,k&4?1:-1]),e='';
 for(let i=0;i<8;i++)for(let j of [1,2,4])if(!(i&j))e+=mSeg(p,v[i],v[i+j],navy,1.8);
 return mFrame(mPoly(p,[v[0],v[1],v[3],v[2]],'#90c1f872',ice)+e+mSeg(p,v[0],v[7],fire,4)+mSeg(p,v[0],v[3],sea,3.5)+mSeg(p,v[3],v[7],ice,3)+[0,3,7].map((j,i)=>{let [x,y]=p(v[j]);return dot(x,y,5,'white')+txt(x+11,y+(j===7?-8:12),['A','C','C₁'][i])}).join('')+mSide('正方体',[['体对角线','√3 a',fire],['底面射影','√2 a',sea],['线面角','约 35.26°']]),[['体对角线',mN(a*Math.sqrt(3))],['射影长度',mN(a*Math.sqrt(2))],['体积',mN(a**3)],['表面积',mN(6*a*a)]])
});
M('solid','柱与锥的平行截面',3,'volume','将等底等高的圆柱和圆锥水平切开。截面的高度从底部向上增加，阴影显示当前截面，图形按比例缩放。','当截平面在一半高度处时，两截面积之比是多少？','由相似三角形，圆锥的截面半径是底半径的一半，面积是圆柱截面的四分之一。整个圆锥体积是圆柱体积的三分之一。',[mx('底半径 r',1,4,.5,3),mx('高度 h',3,9,.5,7)],([r,h],u)=>{
 let scale=Math.min(23,183/h,98/r),R=r*scale,H=h*scale,Y=224-u*H;
 function el(x,y,r,c){return `<ellipse cx="${x}" cy="${y}" rx="${r}" ry="${r*.24}" fill="${c}" stroke="${navy}" stroke-width="1.7"/>`}
 return mFrame([160,447].map((x,i)=>el(x,224,R,'#c1dafa')+pathD(`M${x-R} 224L${x-(i?0:R)} ${224-H}H${x+(i?0:R)}L${x+R} 224`,navy,2,'#76aef72a')+(i?'':el(x,224-H,R,'#d3e9ff'))+el(x,Y,i?R*(1-u):R,'#ffc16d')+txt(x,270,i?'圆锥':'圆柱')).join('')+line(29,Y,581,Y,fire,1.6,'4 5'),[['截面高度',mN(h*u)],['圆柱截面积',mN(pi*r*r)],['圆锥截面积',mN(pi*r*r*(1-u)**2)],['锥 / 柱',mN((1-u)**2)]])
});
M('spacevec','三维坐标与正交分解',3,'spacevec','绕 z 轴观察空间向量 OP。三段折线给出 x、y、z 分量，虚线勾勒坐标投影。','改变 z 的符号，向量的模和水平投影的长度如何变化？','长度由坐标平方和决定，z 变号不改变模，且水平投影由 x 与 y 决定。',[mx('坐标 x',-3,3,1,3),mx('坐标 y',-3,3,1,2),mx('坐标 z',-3,3,1,2),mTilt],([x,y,z,h],u)=>{
 let p=mProject(u,h,22),o=[0,0,0],A=[x,0,0],B=[x,y,0],C=[x,y,z],coords=[[5,0,0],[0,5,0],[0,0,5]];
 return mFrame(coords.map((v,i)=>mArrow(p,o,v,Mgray)+txt(p(v)[0]+8,p(v)[1],['x','y','z'][i],navy,14)).join('')+mSeg(p,o,A,ice,3)+mSeg(p,A,B,sea,3)+mSeg(p,B,C,Mviolet,3)+mSeg(p,o,B,Mgray,1.6,'4 4')+mArrow(p,o,C,fire)+dot(...p(C),5,fire)+mSide('P('+x+', '+y+', '+z+')',[['长度平方',x*x+y*y+z*z,fire],['xOy 面投影长度',mN(Math.hypot(x,y)),sea],['到 xOy 面距离',Math.abs(z),Mviolet]]),[['向量长度',mN(Math.hypot(x,y,z))],['水平投影',mN(Math.hypot(x,y))],['z 分量',z]])
});
M('plane','方向向量与平面法线',3,'normal','蓝色为水平面，橙色是长度4的向量。上方紫色为平面法线，绿色为向量在平面内的投影。','使向量与平面垂直，投影长度和它与上方法线的夹角分别是多少？','线面角90°时投影为零，向量与向上的法线平行同向，此时夹角为0°。',[mx('线面角 θ',0,90,5,35,'°'),mTilt],([a,h],u)=>{
 let p=mProject(u,h,23,200,160),o=[0,0,0],v=[4*cs(radians(a)),0,4*sn(radians(a))],f=[v[0],0,0],n=[0,0,5];
 return mFrame(mPoly(p,[[-3,-3,0],[4,-3,0],[4,3,0],[-3,3,0]],'#a7cefc8a',ice)+mArrow(p,o,n,Mviolet)+mArrow(p,o,f,sea)+mArrow(p,o,v,fire)+mSeg(p,v,f,Mgray,1.5,'4 4')+dot(...p(o),4,navy)+mSide('线面关系',[['与平面夹角',a+'°',fire],['与法线夹角',(90-a)+'°',Mviolet],['投影长度',mN(v[0]),sea]]),[['垂直分量',mN(v[2])],['平面投影',mN(v[0])],['线面角正弦',mN(sn(radians(a)))]])
});
// 解析几何用等比例坐标，圆和角度不会被拉伸。
const geom=()=>mAxes(-10,10,-6,6,121,31,368,220.8);
const mEllipse=(g,x,y,a,b,stroke=ice,fill='none')=>`<ellipse cx="${g.X(x)}" cy="${g.Y(y)}" rx="${Math.abs(g.X(a)-g.X(0))}" ry="${Math.abs(g.Y(b)-g.Y(0))}" fill="${fill}" stroke="${stroke}" stroke-width="2.6"/>`;
M('lines','直线的方向和斜率',4,'line','绕固定点 (0,b) 转动直线，直线上的两点用橙色标出。竖直时单独显示直线方程。','把转角设为180°，拖到一半再前后移动。何时斜率从正数跳到负数？','达到90°时直线竖直，斜率不存在。经过90°后，倾斜角继续变大，斜率由负的很大绝对值逐渐接近0。',[mx('转角上限',15,180,15,180,'°'),mx('定点纵坐标 b',-2,2,.5,1)],([a,b],u)=>{
 let g=geom(),d=a*u,x=cs(radians(d)),y=sn(radians(d)),vertical=Math.abs(x)<1e-9;
 return mFrame(g.draw(g.seg(-12*x,b-12*y,12*x,b+12*y,ice,3)+g.seg(0,b,4*x,b,sea,2,'3 4')+g.seg(4*x,b,4*x,b+4*y,sea,2,'3 4')+g.pt(0,b)+g.pt(4*x,b+4*y))+mCaption(vertical?'竖直直线 x = 0':'两点的纵坐标差 ÷ 横坐标差 = 斜率'),[['转角',mN(d,1)+'°'],['斜率',vertical?'不存在':mN(y/x)],['横坐标差',mN(4*x)],['纵坐标差',mN(4*y)]])
});
M('linedist','点到直线的垂足',4,'linedist','点 P=(2,3)，蓝线 y=kx+b。把直线上任意点移到垂足附近，比较橙色斜线和绿色垂线段。','当连接点横坐标等于垂足横坐标时，两条线段怎样？','两线段重合，距离达到最小。把点代入一般式，取绝对值后除以法向量长度，即得最短距离。',[mx('斜率 k',-1.5,1.5,.25,.5),mx('截距 b',-2,2,.5,-1)],([k,b],u)=>{
 let g=geom(),f=x=>k*x+b,t=(2+k*(3-b))/(1+k*k),x=-2+4*u,dist=s=>Math.hypot(s-2,f(s)-3);
 x=u<.5?-2+2*u*(t+2):t+(u-.5)*2*(3-t);
 return mFrame(g.draw(g.curve(f)+g.seg(2,3,x,f(x),fire,2.5)+g.seg(2,3,t,f(t),sea,3.3)+g.pt(2,3,navy)+g.pt(x,f(x))+g.pt(t,f(t),sea))+mCaption('进度 50% 时橙色点经过垂足'),[['垂足横坐标',mN(t)],['当前长度',mN(dist(x))],['最短距离',mN(dist(t))]])
});
M('circle','直线截圆与弦长',4,'chord','蓝色圆心固定在原点。直线保持到圆心的距离 d 并绕圆心转动，橙色标出公共部分。','将 d 从0调到超过半径，交点数经历哪些变化？','d＜r 时两个交点，d=r 时切于一点，d＞r 时没有交点。只转动直线且不改变 d，弦长不变。',[mx('半径 r',1,5,.5,4),mx('距离 d',0,6,.5,2)],([r,d],u)=>{
 let g=geom(),x=cs(u*tau),y=sn(u*tau),A=t=>[d*x-t*y,d*y+t*x],z=Math.sqrt(Math.max(0,r*r-d*d));
 return mFrame(g.draw(mEllipse(g,0,0,r,r,ice,'#77b9ff17')+g.seg(...A(-13),...A(13),navy)+g.seg(0,0,...A(0),sea,2.8,'4 3')+g.pt(0,0,navy)+g.pt(...A(0),sea,4)+(d<=r?g.seg(...A(-z),...A(z),fire,3.5)+g.pt(...A(z))+g.pt(...A(-z)):''))+mCaption('蓝色为圆，绿色为从圆心到直线的垂线段'),[['位置',d>r?'相离':d===r?'相切':'相交'],['公共点数',d>r?0:d===r?1:2],['弦长',d<r?mN(2*z):'无弦']])
});
M('circles','两圆、连心线与公共弦',4,'circles','蓝圆半径3。绿圆半径可调，动画让两圆心从重合逐渐分离到最大间距。','试试绿色半径2，将圆心距停在1和5，比较两个相切位置。','当圆心距是半径之差的绝对值时内切，是半径和时外切。夹在两者之间时，有一条共同弦。半径相同且同心时重合。',[mx('绿圆半径',1,4,.5,2),mx('最终圆心距',0,9,.5,6)],([r,end],u)=>{
 let g=geom(),d=end*u,a=3,b=r,x1=-d/2,x2=d/2,lo=Math.abs(a-b),hi=a+b,z=d===0&&a===b?'重合':Math.abs(d-hi)<1e-7?'外切':Math.abs(d-lo)<1e-7?'内切':d>hi?'外离':d<lo?'内含':'相交',h=d?x1+(d*d+a*a-b*b)/(2*d):0,w=Math.sqrt(Math.max(0,a*a-(h-x1)**2)),show=['外切','内切','相交'].includes(z);
 return mFrame(g.draw(mEllipse(g,x1,0,a,a)+mEllipse(g,x2,0,r,r,sea)+g.seg(x1,0,x2,0,navy,2)+g.pt(x1,0,ice)+g.pt(x2,0,sea)+(show?g.seg(h,w,h,-w,fire,3)+g.pt(h,w)+g.pt(h,-w):''))+mCaption('两圆的交点用橙色标出'),[['圆心距',mN(d)],['半径差绝对值',lo],['半径和',hi],['位置关系',z]])
});
M('ellipse','椭圆与两个焦点',4,'ellipse','橙色点 P 沿椭圆运动，蓝色图钉是焦点。绳的两段长度各自变化，总长始终为 2a。','固定 a，逐渐增加 c。短半轴 b 与离心率 e 怎样变？','由 b²=a²−c²，焦距增大时短轴缩短，离心率 c/a 变大。c=0 时两焦点重合，得到圆这一特殊情形。',[mx('长半轴 a',3,7,.5,5),mx('半焦距 c',0,6.5,.5,3)],([a,c],u)=>{
 let g=mAxes(-9,9,-7.5,7.5,173,32,264,220),b=Math.sqrt(Math.max(0,a*a-c*c)),x=a*cs(tau*u),y=b*sn(tau*u),valid=a>c;
 let mark=valid?mEllipse(g,0,0,a,b)+g.seg(-c,0,x,y,fire,2.8)+g.seg(x,y,c,0,fire,2.8)+g.pt(x,y):a===c?g.seg(-c,0,c,0,fire,4):'';
 return mFrame(g.draw(mark+g.pt(-c,0,ice)+g.pt(c,0,ice))+
 txt(81,95,'PF₁',fire)+txt(81,124,valid?mN(Math.hypot(x+c,y)):'—',navy,20)+txt(522,95,'PF₂',fire)+txt(522,124,valid?mN(Math.hypot(x-c,y)):'—',navy,20)+
 mCaption(!valid?a===c?'绳长等于焦距，轨迹退化为线段':'绳长小于焦距，没有符合条件的点':c===0?'两焦点重合，得到圆':'焦半径之和 PF₁ + PF₂ = '+2*a),
 [['绳长 2a',2*a],['焦距 2c',2*c],['短半轴 b',valid?mN(b):'—'],['离心率',valid?mN(c/a):'—']])
});
M('hyper','双曲线与渐近线',4,'hyper','固定实轴沿 x 轴。蓝色为双曲线的两支，灰色虚线为渐近线，点 P 沿右支移动。','改变虚半轴 b，比较距离差、焦距、渐近线的斜率。','两段距离差的绝对值始终是2a，焦距为 2√(a²+b²)，渐近线斜率是 ±b/a。',[mx('实半轴 a',1,4,.5,3),mx('虚半轴 b',1,4,.5,2)],([a,b],u)=>{
 const g=geom(),c=Math.hypot(a,b),f=y=>a*Math.sqrt(1+y*y/b**2),ym=Math.min(5.2,b*Math.sqrt((9/a)**2-1)),y=(u*2-1)*ym,x=f(y);
 let s=[-1,1].map(z=>g.curve(x=>z*x*b/a,Mgray,-10,10,'5 5')+pathD(curveD(t=>[g.X(z*f(t*12-6)),g.Y(t*12-6)]),ice,2.6)).join('');
 return mFrame(g.draw(s+g.seg(-c,0,x,y,fire)+g.seg(c,0,x,y,fire)+g.pt(-c,0,navy)+g.pt(c,0,navy)+g.pt(x,y))+mCaption('距离差的绝对值 = '+mN(Math.hypot(x+c,y)-Math.hypot(x-c,y))),[['焦距',mN(2*c)],['离心率',mN(c/a)],['渐近线斜率','±'+mN(b/a)]])
});
M('parabola','抛物线的焦点与准线',4,'parabola','点 P 在 y²=2px 上滑动。橙线段连接焦点，绿线段从 P 垂直落向准线。','当 P 经过顶点，两条线段长度为多少？将 p 增大后开口有何变化？','两段始终等长。顶点处它们的长度都是 p/2。固定 x＞0 时，p 越大，纵坐标绝对值越大。',[mx('参数 p',1,6,.5,2)],([p],u)=>{
 const g=geom(),Y=Math.min(5.6,Math.sqrt(17*p)),y=Y*(2*u-1),x=y*y/(2*p);
 return mFrame(g.draw(pathD(curveD(t=>[g.X((12*t-6)**2/(2*p)),g.Y(12*t-6)]),ice,2.8)+g.seg(-p/2,-6,-p/2,6,sea,2.1,'6 4')+g.seg(-p/2,y,x,y,sea,2.7)+g.seg(p/2,0,x,y,fire,2.7)+g.pt(p/2,0,navy)+g.pt(-p/2,y,sea)+g.pt(x,y))+mCaption('焦点 ('+p/2+', 0)　·　准线 x = −'+p/2),[['横坐标',mN(x)],['纵坐标',mN(y)],['到焦点',mN(Math.hypot(x-p/2,y))],['到准线',mN(x+p/2)]])
});
M('conicline','椭圆弦与中点轨迹',4,'midchord','椭圆 x²/25+y²/9=1，直线 y=kx+b 平行移动。橙色为交点，绿色为中点，虚线给出弦中点的轨迹方向。','把斜率设为0，观察水平弦中点。再改变斜率，所有平行弦中点还共线吗？','中点 (x₀,y₀) 满足 x₀/25+ky₀/9=0，与截距无关，所以共线。相切时两个交点合并，直线再移就不相交。',[mx('斜率 k',-1.5,1.5,.25,.5),mx('移动范围',1,7,1,5)],([k,l],u)=>{
 let g=geom(),b=(u*2-1)*l,f=x=>k*x+b,A=9+25*k*k,B=50*k*b,C=25*b*b-225,D=B*B-4*A*C,x=-B/(2*A),s=Math.sqrt(Math.max(D,0))/(2*A);
 return mFrame(g.draw(mEllipse(g,0,0,5,3)+g.curve(f,navy)+g.seg(25*k,-9,-25*k,9,sea,1.7,'4 4')+(D>=-1e-7?g.seg(x-s,f(x-s),x+s,f(x+s),fire,3.4)+g.pt(x-s,f(x-s))+g.pt(x+s,f(x+s))+g.pt(x,f(x),sea):''))+mCaption('当前截距 b = '+mN(b,2)),[['交点数',Math.abs(D)<1e-7?1:D>0?2:0],['弦长',D>1e-7?mN(2*s*Math.hypot(1,k)):'—'],['中点坐标',D>1e-7?'('+mN(x,2)+', '+mN(f(x),2)+')':'—']])
});
M('sequence','数列的项与前 n 项和',0,'sequence','蓝色柱子代表当项，绿色折线表示到该项为止的和，两图分别按自身范围显示。数列项为 a₁+(n−1)d。','把公差调为负数。哪一项之后，右边的点开始降低？','Sₙ−Sₙ₋₁=aₙ。aₙ 变负时总和下降，aₙ=0 时相邻两次总和相同。',[mx('首项',-5,12,1,8),mx('公差',-4,4,1,-2)],([a,d],u)=>{
 const k=mStamp(1,10,u),v=times(10,i=>a+d*i),sum=times(10,i=>(i+1)*(2*a+d*i)/2);
 let panel=(x,arr0,isSum)=>{
  const top=Math.max(1,...arr0),bottom=Math.min(0,...arr0),Y=v=>211-150*(v-bottom)/(top-bottom),X=i=>x+23+i*25;
  return line(x,Y(0),x+268,Y(0),navy,1.4)+seq(10,i=>txt(X(i),248,i+1,navy,12))+
  seq(k,i=>isSum?(i?line(X(i-1),Y(arr0[i-1]),X(i),Y(arr0[i]),sea,2.7):'')+dot(X(i),Y(arr0[i]),5,i===k-1?fire:sea,'#fff',1):mBar(X(i)-7,Math.min(Y(0),Y(arr0[i])),14,Math.abs(Y(0)-Y(arr0[i])),i===k-1?fire:ice))+txt(x+130,27,isSum?'累计和 Sₙ':'当项 aₙ',isSum?sea:ice)
 };
 return mFrame(panel(23,v,false)+panel(320,sum,true)+mCaption('横坐标为正整数下标 n'),[['项数 n',k],['当项',v[k-1]],['前 n 项和',sum[k-1]],['上一次和',sum[k-2]||0]])
});
M('telescope','裂项相消的过程',0,'sumtech','每一项 1/[k(k+1)] 拆为 1/k−1/(k+1)。浅灰色项相互抵消，保留首尾两项。','当项数从3增加到8，哪些项保留？部分和会超过1吗？','恒有 Sₙ=1−1/(n+1)，其值小于1。把两项并列就能看出相消关系，也能用于归纳证明。',[mx('项数上限',2,9,1,8)],([n],u)=>{
 let k=mStamp(1,n,u),x=i=>45+i*56;
 return mFrame(txt(305,32,'1/k − 1/(k+1)')+seq(k,i=>txt(x(i),95,i?'1/'+(i+1):'1',i?Mgray:ice,17)+txt(x(i+1),158,'−1/'+(i+2),i+1===k?fire:Mgray,16)+line(x(i),105,x(i+1),138,'#bed1e8',1.3))+
 seq(k-1,i=>line(x(i+1),110,x(i+1),137,sea,2.2,'3 3'))+rect(130,196,350,46,'white','#c4d6ed',10)+txt(305,226,'S = 1 − 1/'+(k+1)+' = '+k+'/'+(k+1),navy,20)+mCaption('绿色竖线连接一对互相抵消的项'),[['部分和项数',k],['部分和',mN(k/(k+1),5)],['距 1 的差',mN(1/(k+1),5)]])
});
M('tangent','从割线到切线',1,'deriv','在 y=x² 上固定横坐标 x₀。让第二点从 x₀+h 靠近第一个点，橙色割线逐渐贴近绿色切线。','让 h 从正方向和负方向分别趋近0，斜率趋向同一个数吗？','当 h≠0 时差商为 2x₀+h。左右极限都是 2x₀。终点直接画切线并显示导数，原差商在 h=0 时没有定义。',[mx('切点 x₀',-2,2,.5,1),mx('起始增量 h',-2,2,.25,1.5)],([a,b],u)=>{
 const h=b*(1-u),s=a+h,k=2*a+h,f=x=>x*x,t=x=>2*a*(x-a)+a*a,g=mAxes(-4.6,4.6,-3,Math.max(7,(a+b)**2+1));
 return mFrame(g.draw(g.curve(f)+g.curve(t,sea)+(h?g.curve(x=>k*(x-a)+a*a,fire):'')+g.pt(s,f(s))+g.pt(a,f(a),navy))+mCaption(h?'橙线为割线 · 绿线为切线':'h = 0，显示的是极限位置'),[['当前 h',mN(h,4)],['差商',h?mN(k,4):'未定义'],['导数',mN(2*a)],['切点纵坐标',mN(a*a)]])
});
M('cubic','导数变号与函数极值',1,'extrema','左图 f(x)=x³−3ax，右图 f′(x)=3x²−3a。两个橙点的横坐标相同，左图短线表示切线。','逐渐把 a 减小到0。导数在0处等于0时，左图是否一定有极值？','a=0 时，导数在0两侧都为正，原函数全程递增。a＞0 时导数有两个变号零点，原函数出现一个极大值和一个极小值。',[mx('参数 a',-1,2,.25,1)],([a],u)=>{
 let x=-2+4*u,f=z=>z**3-3*a*z,d=z=>3*z*z-3*a,H=Math.max(6,Math.abs(f(2))),g=mAxes(-2.2,2.2,-H-1,H+1,37,54,223,167),j=mAxes(-2.2,2.2,-8,16,344,54,222,167);
 return mFrame(g.draw(g.curve(f)+g.curve(z=>f(x)+d(x)*(z-x),fire,x-.55,x+.55)+g.follow(x,f(x)))+j.draw(j.curve(d,sea)+j.follow(x,d(x)))+txt(141,25,'原函数 f',ice)+txt(456,25,'导函数 f′',sea)+mCaption(a>0?'两个极值点 · x = ±'+mN(Math.sqrt(a)):'函数保持递增'),[['x',mN(x)],['f(x)',mN(f(x))],['f′(x)',mN(d(x))],['切线',Math.abs(d(x))<1e-8?'水平':d(x)>0?'向上倾斜':'向下倾斜']])
});
M('counting','分类与分步计数树',5,'count','从左边一个起点出发，第一步有 m 种选项，每种再分出 n 种。逐条高亮完整路径。','只做第一步有多少种方案？如果每一步都要做，应该用加法还是乘法？','每个第一步都能接上 n 种后续方案，一共 m 组，每组 n 条路径。总数是 m×n。',[mx('第一步 m',2,5,1,3),mx('第二步 n',1,5,1,3)],([m,n],u)=>{
 const k=mStamp(0,m*n-1,u),a=Math.floor(k/n),Y=i=>31+229*(i+.5)/(m*n);
 return mFrame(seq(m,i=>{let y=Y((i+.5)*n-.5);return line(66,146,233,y,i===a?fire:Mgray,i===a?3:1.6)+seq(n,j=>{let q=n*i+j;return line(233,y,383,Y(q),q===k?fire:Mgray,q===k?3:1.4)+dot(383,Y(q),Math.min(6,97/(m*n)),q===k?fire:ice,'white',1)})+dot(233,y,13,i===a?fire:ice,'white',1.7)+txt(233,y+5,i+1,'white',14)})+
 dot(66,146,12,navy)+txt(63,119,'起点')+txt(233,23,'第一步')+txt(384,23,'第二步')+txt(505,123,'第 '+(k+1)+' 条')+txt(505,159,'('+ (a+1)+', '+ (k%n+1)+')',fire,23)+txt(507,199,'合计 '+m*n+' 条',sea),[['当前一级',a+1],['当前二级',k%n+1],['完整方案',m*n+' 种']])
});
M('pascal','杨辉三角与二项式系数',5,'binomial','从第0行开始，边界是1，内部的数由上方左右两数相加得到。第 n 行对应 (1+x)ⁿ。','对照第4行的两个对称位置。哪两个数相加得到第5行的10？','C(5,2)=C(4,1)+C(4,2)=4+6。第 n 行左右对称，行和是2ⁿ。',[mx('展开次数 n',1,8,1,6)],([n],u)=>{
 let r=mStamp(0,n,u),k=Math.floor(r/2),X=(i,j)=>305+(j-i/2)*51,Y=i=>29+i*28;
 return mFrame((k?line(X(r-1,k-1),Y(r-1),X(r,k),Y(r),fire,2.4)+line(X(r-1,k),Y(r-1),X(r,k),Y(r),fire,2.4):'')+
 seq(n+1,i=>txt(32,Y(i)+4,'n='+i,navy,12)+seq(i+1,j=>{let hit=i===r&&j===k,pre=k&&i===r-1&&(j===k-1||j===k);return rect(X(i,j)-19,Y(i)-11,38,22,hit?fire:pre?sea:i===r?'#cfe1ff':'white',i<=r?'#adc5e3':'#dce5f0',7,1)+txt(X(i,j),Y(i)+5,choose(i,j),hit||pre?'white':i>r?Mgray:navy,14)}))+mCaption('高亮行对应 (1+x) 的 '+r+' 次方'),[['当前行',r],['中间系数',choose(r,k)],['行和',2**r]])
});
M('sampling','分层抽样的配额',5,'sample','把学校分为三层，年级人数为300、400、500人。每个点代表10人，逐层高亮与抽样比例相应的名额。','让抽样比例为20%，三层各要抽多少人？每一层的抽样比例相同吗？','按相同抽样比，三层分别为60、80、100人。高亮点用于演示配额，实际抽取还要在每层随机选取个体。',[mx('抽样比例',10,80,10,20,'%')],([r],u)=>{
 const nums=[30,40,50],count=(i)=>Math.floor(nums[i]*r/100*Math.min(1,Math.max(0,3*u-i))+1e-9);
 return mFrame(nums.map((n,i)=>txt(110+i*194,36,'高'+['一','二','三'][i]+' · '+n*10+' 人')+seq(n,j=>dot(51+29*(j%5)+194*i,65+17*Math.floor(j/5),6,j<count(i)?[ice,sea,fire][i]:'#d5e1f0','none'))+txt(110+i*194,252,'抽取 '+count(i)*10+' 人',navy,16)).join('')+mCaption('每个圆点代表 10 人'),[['最终高一',3*r+' 人'],['最终高二',4*r+' 人'],['最终高三',5*r+' 人'],['总样本量',12*r+' 人']])
});
M('histogram','组距与频率密度',5,'hist','前三组宽度为2、w、4，频率分别为0.2、0.5、0.3。调整中间组宽度，观察面积不变时高度怎样变化。','第二组一直含一半数据，它会始终是最高的一组吗？','不一定。第二组频率密度是 0.5/w，w 大于5时它比第一组更低。直方图中表示频率的是面积。',[mx('中间组宽 w',1,8,1,4)],([w],u)=>{
 let widths=[2,w,4],p=[.2,.5,.3],sc=510/(6+w),h=p.map((v,i)=>v/widths[i]),s=171/Math.max(...h);
 return mFrame(arr(47,231,578,231)+arr(47,231,47,26)+txt(125,24,'频率密度',navy,15)+seq(3,i=>{
 let base=[0,2,2+w][i],x=47+sc*base,sw=sc*widths[i],sh=s*h[i],run=Math.max(0,Math.min(1,3*u-i));
 return rect(x,231-sh,sw,sh,'#ffffff80',Mgray,0,1.5)+mBar(x,231-sh,run*sw,sh,[ice,sea,fire][i])+
 txt(x+sw/2,220-sh,num(h[i],3),navy,13)+txt(x+sw/2,237-sh/2,p[i]*100+'%','white',13)+txt(x,252,base,navy,14)
 })+txt(557,252,6+w,navy,14)+mCaption('矩形上方为密度，内部为频率'),[['第一组密度',0.1],['第二组密度',mN(.5/w)],['第三组密度',.075],['总频率',1]])
});
M('stats','均值、中位数与离散程度',5,'variance','固定前四个数据为2、4、5、7。第五个数据从5变化到设定值，圆点标出所有观测值。','把第五个值逐渐调大，比较两种代表值对极端数据的反应。','当第五个值超过5后，中位数一直是5，平均数仍在变化。方差以每个离差平方的平均值计算。',[mx('第五个数的终值',0,30,1,25)],([a],u)=>{
 let vals=[2,4,5,7,5+u*(a-5)],mu=vals.reduce((s,x)=>s+x,0)/5,mid=[...vals].sort((a,b)=>a-b)[2],v=vals.reduce((s,x)=>s+(x-mu)**2,0)/5,X=x=>48+17*x;
 return mFrame(arr(35,222,577,222)+seq(7,i=>txt(X(i*5),244,i*5,navy,14)+line(X(i*5),218,X(i*5),226))+
 line(X(mu),33,X(mu),221,sea,2.7,'5 4')+line(X(mid),43,X(mid),221,Mviolet,2,'4 3')+
 vals.map((x,i)=>line(X(mu),55+36*i,X(x),55+36*i,Mgray,2)+dot(X(x),55+36*i,7,i===4?fire:ice,'white',1.4)+txt(X(x)+15,60+36*i,mN(x,1),navy,14,'start')).join('')+txt(428,37,'绿色 · 平均数',sea)+txt(427,62,'紫色 · 中位数',Mviolet)+mCaption('水平线段长度是各点到均值的距离'),[['平均数',mN(mu)],['中位数',mN(mid)],['方差',mN(v)],['标准差',mN(Math.sqrt(v))]])
});
M('probtree','条件概率树',5,'totalprob','先分甲、乙两个来源，再分成功与失败。每条完整路径的概率是两个分支概率相乘。橙色高亮当前路径。','提高甲的来源占比，成功样本中来自甲的比例一定等于甲的来源占比吗？','先把两条成功路径相加得到总成功概率，再用甲成功的路径概率除以它。不同来源成功率不同时要区分条件的方向。',[mx('甲的占比',10,90,5,60,'%'),mx('甲成功率',0,100,5,75,'%'),mx('乙成功率',0,100,5,50,'%')],([p,a,b],u)=>{
 let k=mStamp(0,3,u),p1=p*a/10000,p2=(100-p)*b/10000,percent=n=>mN(100*n,2)+'%';
 return mFrame(dot(38,146,7,navy)+seq(2,i=>{
 let y=80+i*130,m=i?100-p:p,q=i?b:a;
 return line(38,146,214,y,Math.floor(k/2)===i?fire:Mgray,2.6)+rect(96,(146+y)/2-15,49,24,'white',Mgray,7,1)+txt(120,(146+y)/2+2,m+'%',navy,13)+dot(214,y,17,i?ice:sea)+txt(214,y+5,i?'乙':'甲','white',15)+seq(2,j=>{
 let h=y+(j?37:-37),z=j?100-q:q;
 return line(231,y,406,h,k===i*2+j?fire:Mgray,2.6)+txt(306,(y+h)/2+(j?19:-7),z+'%',navy,14)+dot(406,h,6,k===i*2+j?fire:navy)+txt(447,h+6,j?'失败':'成功',j?navy:sea)+txt(531,h+6,percent(m*z/1e4),navy,16)
 })
 })+mCaption('同一路径相乘，互斥路径相加'),[['甲且成功',percent(p1)],['乙且成功',percent(p2)],['总成功率',percent(p1+p2)],['成功中甲占比',p1+p2?percent(p1/(p1+p2)):'无定义']])
});
function mRandom(seed){let q=seed>>>0;return ()=>{q=(Math.imul(1664525,q)+1013904223)>>>0;return q/4294967296}}
M('frequency','投点估计圆周率',5,'simulate','在正方形中均匀模拟投点。落入内切圆的点用绿色表示，圆外为橙色。编号决定一组可回放的模拟点。','逐渐增加投点数，估计值是否总向 π 靠近？换一个样本编号再比较。','单位圆面积与正方形面积之比为 π/4，所以 π 可以用4倍的圆内频率估计。样本量增大通常会减小波动，一次误差仍可能变大。',[mx('投点总数',50,500,50,300),mx('样本编号',1,30,1,7)],([N,s],u)=>{
 let n=mStamp(1,N,u),rng=mRandom(3427*s),inside=0,points=seq(n,i=>{let x=rng()*2-1,y=rng()*2-1,yes=x*x+y*y<=1;if(yes)inside++;return dot(188+112*x,144+112*y,2.8,yes?sea:fire,'none')});
 return mFrame(rect(76,32,224,224,'#fff',navy,0)+dot(188,144,112,'#def4ee',sea,1.8)+points+mSide('面积比例',[['圆内点',inside,sea],['圆外点',n-inside,fire],['估计 π',mN(4*inside/n,5),ice]]),[['已投点',n],['圆内频率',mN(inside/n,4)],['估计值',mN(4*inside/n,4)],['绝对误差',mN(Math.abs(4*inside/n-pi),4)]])
});
M('distribution','离散分布与期望',5,'expect','X 可取0、2、6。先设 P(X=0)，再设余下概率分给2的比例。柱高代表概率，绿线代表期望位置。','让最右侧结果的概率增大，期望和方差怎样变化？期望一定能实际取到吗？','期望是概率加权平均，可能不在可取值中。方差同时受各结果离均值距离和概率影响，未必随期望单调变化。',[mx('取 0 的概率',0,100,5,20,'%'),mx('余量中取 2 的比例',0,100,5,50,'%')],([a,b],u)=>{
 let p=[a/100,(1-a/100)*b/100,(1-a/100)*(1-b/100)],xs=[0,2,6],mu=2*p[1]+6*p[2],v=4*p[1]+36*p[2]-mu*mu,X=x=>87+x*72,k=mStamp(0,2,u);
 return mFrame(line(35,222,570,222)+xs.map((x,i)=>mBar(X(x)-27,222-p[i]*174,54,p[i]*174,k===i?fire:ice)+txt(X(x),210-p[i]*174,mN(p[i],3),navy,14)+txt(X(x),246,x)).join('')+line(X(mu),26,X(mu),227,sea,2,'4 4')+mCaption('高亮项对期望的贡献为 '+xs[k]+' × '+mN(p[k])+' = '+mN(xs[k]*p[k])),[['概率和',1],['期望',mN(mu)],['方差',mN(v)]])
});
M('binomial','二项分布的形状',5,'bern','独立试验 n 次，每次成功概率为 p。每根柱子给出恰好成功 k 次的概率，高亮项随进度向右移动。','保持 n，比较 p=0.2 和 p=0.8。两幅分布图有什么对称性？','成功和失败的角色互换，概率柱关于 k=n/2 镜像对称。两分布方差相同，期望之和等于 n。',[mx('试验次数 n',2,12,1,8),mx('成功率 p',0,100,5,50,'%')],([n,P],u)=>{
 let p=P/100,k=mStamp(0,n,u),values=times(n+1,i=>choose(n,i)*p**i*(1-p)**(n-i));
 return mFrame(mSeries(values,n+1,times(n+1,i=>i),times(n+1,i=>i===k?fire:ice),217,52)+mCaption('成功次数 k = '+k+'，对应概率 '+mN(values[k],5)),[['成功概率',mN(p)],['期望',mN(n*p)],['方差',mN(n*p*(1-p))],['概率和',mN(values.reduce((s,v)=>s+v,0))]])
});
M('urn','放回与不放回抽样',5,'hyperprob','总体10个球，指定红球数和抽取数量。青色柱为不放回抽样，橙色圆点为同样比例下独立放回抽样。','为什么有些次数在不放回抽取时绝不可能发生？','不放回时取出的红球不能超过总体的红球数。两种模型期望相同，不放回时波动通常较小。',[mx('红球数',1,9,1,3),mx('抽取数 n',2,8,1,5)],([m,n],u)=>{
 let k=mStamp(0,n,u),p=m/10,v=times(n+1,i=>choose(m,i)*choose(10-m,n-i)/choose(10,n)),w=v.map((_,i)=>choose(n,i)*p**i*(1-p)**(n-i)),h=Math.max(...v,...w),X=i=>55+(i+.5)*500/(n+1),Y=s=>230-164*s/h;
 return mFrame(txt(174,27,'柱形 · 不放回',sea)+txt(433,27,'圆点 · 放回',fire)+line(47,230,568,230)+v.map((z,i)=>mBar(X(i)-13,Y(z),26,230-Y(z),i===k?ice:sea)+dot(X(i),Y(w[i]),5,fire,'white',1)+txt(X(i),249,i,navy,14)).join('')+mCaption('抽到红球的个数'),[['红球数 k',k],['不放回概率',mN(v[k],4)],['放回概率',mN(w[k],4)],['共同期望',mN(n*p)]])
});
function mCDF(x){
 if(Math.abs(x)<1e-10)return .5;
 const z=Math.abs(x),t=1/(1+.2316419*z),a=.3989422804014327*Math.exp(-z*z/2)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+1.330274429*t))));
 return x>=0?1-a:a
}
M('normal','正态曲线与区间概率',5,'normaldist','阴影从均值向两边扩展。横轴按真实数值标记，曲线下的面积表示落入该区间的概率。','固定半宽，增大标准差，阴影面积怎样变化？怎样覆盖大约95.45%的概率？','固定区间时，标准差越大，落入该区间的概率越小。取均值左右2个标准差时，概率约为0.9545。',[mx('均值 μ',-3,3,1,0),mx('标准差 σ',.5,2,.25,1),mx('最终半宽',.5,5,.5,2)],([m,s,a],u)=>{
 let r=a*u,X=x=>305+x*30,Y=x=>231-220*Math.exp(-.5*((x-m)/s)**2)/(s*Math.sqrt(tau)),c=mCDF(r/s)-mCDF(-r/s);
 let fill=curveD(v=>[X(m-r+v*2*r),Y(m-r+v*2*r)])+`L${X(m+r)} 231H${X(m-r)}Z`;
 return mFrame(line(30,231,580,231)+seq(9,i=>txt(X(2*i-8),250,2*i-8,navy,13))+pathD(fill,'none',0,'#65d2b5aa')+pathD(curveD(z=>[X(18*z-9),Y(18*z-9)],170),ice,3)+line(X(m),231,X(m),Y(m),sea,1.7,'4 4')+mCaption('区间 ['+mN(m-r,2)+', '+mN(m+r,2)+']'),[['区间概率',mN(c,5)],['方差',mN(s*s)],['半宽 / σ',mN(r/s)]])
});
M('scatter','散点图、回归线与残差',5,'regression','六个已知点和一个可移动观测点一起拟合直线。竖直虚线连接观测值与预测值，长短对应残差的绝对值。','抬高最右侧观测点，斜率会怎样变化？观察回归线是否仍经过样本中心。','横坐标较极端的点会明显影响斜率。含截距的最小二乘回归线始终经过样本中心。相关性强也不能单凭图形断言因果。',[mx('末点目标高度',0,12,.5,11),mx('中间点高度',1,9,.5,4.5)],([z,t],u)=>{
 let ys=[1,3,3.5,t,6,6.5,7+(z-7)*u],bar=ys.reduce((n,y)=>n+y,0)/7,sxy=ys.reduce((sum,y,i)=>sum+(i-3)*(y-bar),0),syy=ys.reduce((s,v)=>s+(v-bar)**2,0),k=sxy/28,a=bar-4*k,f=x=>a+k*x,g=mAxes(0,8,0,13);
 return mFrame(g.draw(g.curve(f,sea)+ys.map((y,i)=>g.seg(i+1,y,i+1,f(i+1),navy,1.6,'4 3')+g.pt(i+1,y,i===6?fire:ice,6)).join('')+g.pt(4,bar,Mviolet,6))+mCaption('紫色为样本中心 · 橙色为可移动的观测点'),[['回归斜率',mN(k)],['截距',mN(a)],['相关系数 r',mN(sxy/Math.sqrt(28*syy))],['末点残差',mN(ys[6]-f(7))]])
});
M('contingency','列联表与独立性检验',5,'indtest','两组各50人。控制两组的目标人数，比较观察频数与按独立假设算出的期望频数。演示采用自由度1、5%临界值3.841。','保持总达标人数为50，让两组的达标人数逐渐拉开，统计量将怎样变化？','两组比例相同意味着观察频数等于期望频数，此时统计量为0。差距增大时统计量增大，显著关联不意味着存在因果关系。',[mx('甲组最终达标数',5,45,1,30),mx('乙组最终达标数',5,45,1,20)],([x,y],u)=>{
 let a=Math.round(25+(x-25)*u),b=Math.round(25+(y-25)*u),c=a+b,e=c/2,z=100*(a-b)**2/(c*(100-c));
 return mFrame(['达标','未达标','合计'].map((s,j)=>txt(176+j*96,48,s)).join('')+[[a,50-a,50],[b,50-b,50],[c,100-c,100]].map((row,i)=>txt(75,92+i*54,['甲组','乙组','合计'][i])+row.map((v,j)=>rect(132+j*96,61+54*i,88,47,i===2||j===2?'#dbe9f8':Math.abs(v-(j===0?e:50-e))>4?'#ffdfc6':'#ccf3e6','#acbfd3',6,1)+txt(176+j*96,92+i*54,v,navy,18)).join('')).join('')+txt(505,74,'χ²',sea,19)+txt(505,110,mN(z),navy,23)+txt(505,161,z>=3.841?'拒绝独立':'不拒绝独立',z>=3.841?fire:sea,16)+mCaption('独立时每组的期望达标人数为 '+e),[['达标率差',mN(2*Math.abs(a-b),1)+' 个百分点'],['统计量 χ²',mN(z)],['临界值',3.841]])
});

// 化学演示的 u 表示进度。粒子尺寸与观察时间按教学需要缩放。
const chemLabs={};labs=chemLabs;
const C=(id,name,area,lesson,prompt,test,answer,params,run)=>simDef(id,name,area,lesson,prompt,test,answer,params,run);
const CF=(svg,values)=>frame(svg,values,6,'演示'),cp=mx,cv='#7958b7',ct='#198879',cy='#e99c24',cr='#df5944',cg='#637994';
const cnum=(v,k=3)=>num(v,k),cClamp=(v,a=0,b=1)=>Math.min(b,Math.max(a,v)),cStep=(u,n)=>Math.min(n-1,Math.floor(u*n));
const cHead=(str,y=26)=>txt(305,y,str,navy,17),cFoot=(str,y=275)=>txt(305,y,str,cg,14);
const cCircle=(x,y,r,col,t='',fs=14)=>dot(x,y,r,col,navy,1.5)+(t?txt(x,y+fs*.34,t,navy,fs):'');
const cTag=(x,y,t,col=navy,w=124)=>rect(x-w/2,y-16,w,32,'#ffffffef',col,11,1.3)+txt(x,y+5,t,col,14);
const cCup=(x,y,w,h,f,color='#b3dff7')=>{
 const level=y+h-h*cClamp(f);
 return rect(x+3,level,w-6,Math.max(.001,h*cClamp(f)-2),color,'none',5,0)+
 (f>.01?pathD(`M${x+3} ${level}q${w/2-3} 6 ${w-6} 0`,'#567697',1.45):'')+
 pathD(`M${x-6} ${y}h6v${h-9}q0 9 10 9h${w-20}q10 0 10-9V${y}h6`,navy,2.5)+seq(4,i=>line(x+2,y+h*(i+1)/5,x+13+(i%2)*7,y+h*(i+1)/5,navy,1.3))
};
function cLineChart(fn,u,top,limit,yname,xname,col=ice,X=277,Y=58,W=275,H=153){
 return plot(X,Y,W,H,t=>fn(t*limit),u,'',yname,0,top,col)+txt(X,Y+H+18,'0',cg,12)+txt(X+W,Y+H+18,cnum(limit,2),cg,12)+txt(X+W*.48,Y+H+19,xname,navy,13)+txt(X-9,Y+4,cnum(top,2),cg,12,'end')
}
function cMotion(x,y,cols,rows,n,u,colors,r=6,dx=21,dy=18){
 return seq(n,i=>dot(x+dx*(i%cols)+dx*.23*sn(i*2.3+u*tau),y+dy*(Math.floor(i/cols)%rows)+dy*.25*cs(i*3.2+u*tau),r,colors[i%colors.length],'#324b73',1.2))
}
const cTone=['#ffb363','#83b7fb','#84dcc8','#d3b4f9'];
function cSwap(x,y,labels,active,mw=140){
 return labels.map((v,i)=>{let cx=x+i*mw;return (i?arr(cx-mw+50,y,cx-50,y,cg,1.9):'')+rect(cx-46,y-23,92,46,i===active?'#ffdfbf':'#fff',i===active?fire:cg,10,1.7)+txt(cx,y+6,v,i===active?'#a03d14':navy,16)}).join('')
}
function cElectrons(u,y=44,left=140,right=457,forward=true){
 return line(left,y,right,y,navy,2.8)+seq(5,i=>{let z=(i+3*u)%5/5;return dot(left+(forward?z:1-z)*(right-left),y,4.8,fire,'white',1)})+arr(forward?267:345,y-18,forward?345:267,y-18,fire,2.4)+txt(305,y-25,'e⁻',fire,14)
}
C('classify','从粒子看物质分类',0,'classify','每组彩球代表一个分子。单质与化合物看元素种类，纯净物与混合物看粒子种类。','选第3种情形。即使都含氧元素，为什么还可能是混合物？','不同结构的 O₂ 与 O₃ 是两种单质。两者相混只含一种元素，也属于混合物。',[cp('样品编号',1,4,1,3)],([k],u)=>{
 const patterns=[['O₂'],['H₂O'],['O₂','O₃'],['O₂','H₂O']][k-1];
 const legend=patterns.includes('H₂O')?'红球表示氧原子，白球表示氢原子':
  patterns.includes('O₃')?'红球表示氧原子：两个一组是 O₂，三个一组是 O₃':'红球表示氧原子：两个一组是 O₂';
 let v=seq(12,i=>{
  let x=140+i%4*109+8*sn(i+u*tau),y=76+Math.floor(i/4)*67+6*cs(1.8*i+u*tau),z=patterns[i%patterns.length];
  let o=dot(0,0,11,'#fa927c',navy,1.6),a=z==='O₂'?dot(19,0,11,'#fa927c',navy,1.6):seq(2,j=>dot(j===0?-14:14,11,z==='O₃'?10:7,z==='O₃'?'#fa927c':'white',navy,1.4));
  return `<g transform="translate(${x} ${y})rotate(${36*sn(i*2+u*tau)})">${a+o}</g>`
 });
 return CF(cHead(patterns.join(' 与 '))+rect(65,43,480,202,'#e6effa80','#94b1d1',14,1.4)+v+cFoot(legend),[['分子种类',patterns.length],['元素种类',[1,2,1,2][k-1]],['判别',['单质','化合物','混合物','混合物'][k-1]]])
});
C('colloid','光路与胶体粒径',0,'colloid','调整分散质的尺度，比较侧面光路。这是粒径分类的示意，亮度并非精确的散射强度。','把粒径从0.5 nm 变到30 nm。侧面观察的光路有何变化？','在可比较的合适条件下，胶体能散射可见光，使侧面光路更明显。大颗粒也会散射，不能仅凭散射测定粒径。',[cp('粒径档位',1,5,1,3)],([n],u)=>{
 let d=[.5,3,30,80,600][n-1],x=47+505*u,r=[1,2,4,5,9][n-1];
 return CF(cHead('分散质粒径 '+d+' nm')+cCup(158,47,299,191,.91,n===5?'#bfd2e1':'#d8eefe')+cMotion(190,92,8,5,40,u,['#9ec6ee','#79aece'],r,34,29)+rect(37,127,63,33,navy)+line(100,143,152,143,cy,4)+
 (n>1?line(159,143,456,143,'#ffd655',n+1)+seq(7,i=>{let a=180+i*43;return line(a,143,a+20*cs(i),143+(i%2?1:-1)*(20+20*sn(i+u*tau)),cy,1.8,'3 4')}):'')+
 line(459,143,558,143,cy,3)+dot(x,143,4,'#fffbcf',cy,1)+cFoot('沿光束侧面观察，图中粒子已放大'),[['直径',d+' nm'],['按粒径分类',n===1?'溶液':n===5?'浊液':'胶体'],['侧面散射',n===1?'很弱':n===5?'浑浊':'可见光路']])
});
C('conduct','电离程度与导电粒子',0,'electrolyte','设有十个一元电解质 HA 的示意单位，图中电离后分成正负离子。在外电场下，正负离子朝相反方向迁移。','把电离百分数从20%调到100%，可定向迁移的离子数如何变化？','固定总量时，每电离一个单位多出两个自由离子。真实导电性还和迁移率、离子电荷及浓度有关。',[cp('电离比例',0,100,10,60,'%')],([d],u)=>{
 let n=d/10;
 return CF(cHead('负极板　　　　　带电粒子迁移　　　　　正极板')+rect(60,54,487,188,'#e8f5fb','#93accd',14,1.4)+rect(56,58,22,178,ice,navy,5)+rect(534,58,22,178,fire,navy,5)+txt(67,151,'−','white',19)+txt(545,151,'+','white',19)+
 seq(10,i=>{let x=212+i%5*48,y=93+Math.floor(i/5)*92;return i<n?cCircle(x-100*u,y-12,11,cTone[0],'+')+cCircle(x+100*u,y+12,11,cTone[1],'−'):cTag(x,y,'HA',cg,38)})+cFoot('橙色为阳离子，蓝色为阴离子'),[['未电离',10-n+' 个'],['阳离子',n+' 个'],['阴离子',n+' 个'],['净电荷',0]])
});
C('ion','中和反应与旁观离子',0,'ionic','将等量的稀盐酸与氢氧化钠溶液混合，反应逐步完成。每个图案代表相同的物质的量，水中原有分子略去。','观察 Na⁺、Cl⁻ 的数目。为何它们不出现在净离子方程式中？','实际消耗的是 H⁺ 和 OH⁻。Na⁺ 与 Cl⁻ 数目未变，可从完整离子式两侧消去。',[cp('初始酸和碱各有',2,6,1,5,'份')],([n],u)=>{
 let k=Math.floor(u*n);
 return CF(cHead('H⁺ + OH⁻ → H₂O')+seq(n,i=>{
  let x=305+(i-(n-1)/2)*81,off=13*sn(i+tau*u);
  return cTag(x,67,'Na⁺',ice,60)+cTag(x,221,'Cl⁻',sea,60)+(i<k?cTag(x,146,'H₂O',cv,64):cTag(x,117+off/2,'H⁺',fire,48)+cTag(x,171-off/2,'OH⁻',navy,56))
 })+cFoot('上下两排是旁观离子'),[['反应进度',k+' 份'],['剩 H⁺',n-k+' 份'],['剩 OH⁻',n-k+' 份'],['生成水',k+' 份']])
});
C('precip','沉淀计量与剩余离子',0,'coexist','向含 Cl⁻ 的溶液中加入 Ag⁺，按完全反应模型计量。每一份 Ag⁺ 结合一份 Cl⁻ 形成白色 AgCl，旁观离子不画出。','达到恰好沉淀后，继续加入 Ag⁺，沉淀会继续增多吗？','Cl⁻ 用尽后沉淀量不再增加。极难溶盐仍有少量溶解，真实浓度需用溶度积计算。',[cp('起始 Cl⁻',2,10,1,6,'份'),cp('最终 Ag⁺',1,12,1,10,'份')],([a,b],u)=>{
 let n=Math.floor(b*u),p=Math.min(a,n);
 return CF(cCup(48,45,205,187,.87,'#bbd5f0')+cMotion(81,100,5,3,Math.abs(a-n),u,[a>n?cTone[1]:cTone[0]],6,32,25)+seq(p,i=>dot(67+i%5*39,217-Math.floor(i/5)*17,7,'#fff','#839cba',1.4))+
 txt(151,31,'Ag⁺ + Cl⁻ → AgCl↓')+cLineChart(t=>Math.min(a,t),n/b,Math.max(a,b),b,'沉淀份数','加入 Ag⁺ / 份',cv,316,70,227,132)+cFoot('蓝色表示 Cl⁻，橙色表示 Ag⁺，白色表示沉淀'),[['加入 Ag⁺',n],['剩余 Ag⁺',n-p],['剩余 Cl⁻',a-p],['沉淀份数',p]])
});
C('redox','氧化数与电子转移',0,'redox','Zn 将电子转移给 Cu²⁺。移动的亮点用来记录电子得失，轨迹只作记账示意。','每消耗一份 Zn，需要几份 Cu²⁺？能否把两侧的电子相加？','氧化与还原共用同一批电子。1 mol Zn 变成 Zn²⁺ 时转移2 mol 电子，正好还原1 mol Cu²⁺。',[cp('反应量',.1,1,.1,.5,'mol')],([m],u)=>{
 let v=cClamp((u-.15)/.68);
 return CF(cHead('Zn + Cu²⁺ → Zn²⁺ + Cu')+cCircle(112,132,51,'#c1cfe4',u<.19?'Zn':'Zn²⁺',23)+cCircle(495,132,51,u<.82?'#b5ddff':'#ffa376',u<.82?'Cu²⁺':'Cu',23)+seq(2,i=>{let s=i?1:-1;return pathD(`M158 132Q305 ${132+107*s} 452 132`,Mgray,1.6,'none','4 5')+cCircle(158+294*v,132+s*214*v*(1-v),12,'#ffe176','−',16)})+txt(112,213,'氧化 · 失电子',cv)+txt(495,213,'还原 · 得电子',sea)+cFoot('电子守恒　失去数 = 得到数'),[['消耗 Zn',m+' mol'],['转移电子',num(m*2)+' mol'],['生成 Cu',m+' mol']])
});
C('balance','配平时逐项数原子',0,'balance','给 Al、O₂ 和 Al₂O₃ 调节系数。分别比较左右两边的铝、氧原子数，橙色强调当前核对的元素。','先把氧配成最小公倍数6，再配铝。为什么不能改下标？','下标改变意味着物质组成改变。最小整数比为4∶3∶2，同时乘同一正整数仍守恒，但系数还能约分。',[cp('Al 系数',1,8,1,2),cp('O₂ 系数',1,6,1,2),cp('Al₂O₃ 系数',1,4,1,1)],([a,b,c],u)=>{
 let ok=a===2*c&&2*b===3*c;
 const row=(sym,y,l,r,k)=>rect(32,y-34,546,68,Math.floor(2*u)%2===k?'#fff5e7':'#edf5ff','none',12)+txt(74,y+5,sym,navy,18)+seq(l,i=>dot(117+i*13,y,5,ice,'none'))+seq(r,i=>dot(377+i*13,y,5,sea,'none'))+txt(306,y+5,l+(l===r?' = ':' ≠ ')+r,l===r?sea:fire,18);
 return CF(cHead(a+' Al + '+b+' O₂ → '+c+' Al₂O₃',37)+row('Al',102,a,2*c,0)+row('O',187,2*b,3*c,1)+cFoot(ok?(a===4?'守恒且为最简整数比':'守恒，系数仍可约分'):'左右原子数还不完全相等'),[['左侧 Al',a],['右侧 Al',2*c],['左侧 O',2*b],['右侧 O',3*c]])
});
C('carbonate','碳酸盐与酸的分步反应',1,'carbonate','向碳酸钠溶液缓慢加入强酸。假设混合均匀且忽略气体溶解等，曲线表示累计放出 CO₂ 的量。','保持酸的加入速度不变，为什么图上先有一段水平线？','先消耗一份 H⁺ 把 CO₃²⁻ 变成 HCO₃⁻，再消耗一份生成 CO₂。酸过量后碳总量限制气体总量。',[cp('碳酸钠',1,8,1,4,'mmol'),cp('酸的最终加入量',2,20,1,10,'mmol')],([a,b],u)=>{
 const t=u*b,f=x=>Math.max(0,Math.min(a,x-a)),h=Math.max(0,Math.min(a,t)-f(t));
 return CF(cCup(55,42,167,180,.52+.29*u)+seq(Math.ceil(h*2),i=>dot(71+(i*33)%123,125+(i*71)%80,4,cv,'none'))+(t>a&&t<2*a?seq(10,i=>dot(76+i*14,204-(160*u*3+i*49)%144,4,'#ffffffaa',ice,1.3)):'')+txt(140,242,t<a?'先生成 HCO₃⁻':t<2*a?'生成 CO₂':'酸已足量',navy,14)+cLineChart(f,u,a,b,'CO₂ / mmol','加入 H⁺ / mmol',sea)+cFoot('分段近似 · 单位 mmol'),[['已加酸',num(t)],['剩 CO₃²⁻',num(Math.max(0,a-t))],['HCO₃⁻',num(h)],['放出 CO₂',num(f(t))]])
});
C('chlorine','次氯酸与次氯酸根的分布',1,'chlorine','仅考虑 HClO 和 ClO⁻ 两种形式，设 pKₐ=7.5。颜色表示模型比例，不是溶液实际颜色。只作平衡计算。','当 pH 等于7.5 时，两种形式各占多少？','由 [ClO⁻]/[HClO]=10^(pH−pKₐ) 得两者各半。模型省略其他平衡。切勿自行调配或混合消毒产品。',[cp('终点 pH',6,10,.5,9)],([end],u)=>{
 let x=6+u*(end-6),p=1/(1+10**(x-7.5));
 return CF(cHead('HClO ⇌ H⁺ + ClO⁻',40)+mBar(61,91,488*p,64,ice)+mBar(61+488*p,91,488*(1-p),64,cv)+txt(151,198,'HClO   '+num(100*p,1)+'%',ice,19)+txt(465,198,'ClO⁻   '+num(100-100*p,1)+'%',cv,19)+cFoot('简化的两组分分布，不用于实际消毒操作'),[['当前 pH',num(x)],['HClO 占比',num(100*p,1)+'%'],['ClO⁻ 占比',num(100-100*p,1)+'%']])
});
C('mole','从质量到微粒数',0,'mole','模型使用 H₂O、CO₂ 和 NaCl。每个标记代表一组微粒，水和二氧化碳按分子计，氯化钠按化学式单位计。','都取1 mol，哪两种分子所含原子总数一样？质量相同吗？','1 mol 水与1 mol 二氧化碳都含3 mol 原子，质量分别约18 g、44 g。1 mol NaCl 对应2 mol 离子。',[cp('物质编号',1,3,1,1),cp('目标物质的量',.5,3,.5,1,'mol')],([k,a],u)=>{
 let v=a*u,m=[0,18,44,58.5][k],n=Math.floor(v*10+1e-8);
 return CF(cHead(['','水 H₂O','二氧化碳 CO₂','氯化钠 NaCl'][k])+
 seq(n,i=>{let x=76+i%6*51,y=66+Math.floor(i/6)*39;return k===3?dot(x-7,y,7,cTone[1])+dot(x+8,y,9,cTone[2]):seq(2,j=>dot(x+(j?12:-12),y+(k===1?8:0),k===1?6:8,k===1?'white':cTone[0]))+dot(x,y,8,k===1?cr:navy)})+
 mSide('n = m / M',[['摩尔质量',m+' g/mol'],['微粒类型',k===3?'化学式单位':'分子',sea],['每组标记','0.10 mol',cv]])+cFoot('图中只画完整的 0.10 mol 组，读数连续计算'),[['物质的量',num(v)+' mol'],['质量',num(m*v)+' g'],['微粒数',num(v*6.022)+'×10²³']])
});
C('gasamt','气体摩尔体积与状态',0,'gas','1 mol 理想气体在设定压力下从273.15 K 变到目标温度。活塞高度按同一比例尺展示气体体积。','温度固定时，外压加倍会怎样？试在 101.3 kPa、273.15 K 核对常用值。','V=nRT/p。固定温度压强加倍，体积减半。标准状况附近每摩尔气体约为22.4 L。',[cp('压力',80,240,.1,101.3,'kPa'),cp('目标温度',250,500,5,375,'K')],([p,t],u)=>{
 let T=273.15+(t-273.15)*u,V=8.314*T/p,H=3.6*V,y=237-H;
 return CF(pathD('M70 28V237H307V28',navy,3)+rect(72,y,233,H,'#b5defc','none')+rect(65,y-13,247,13,cv)+seq(26,i=>dot(87+(i*89)%205+5*sn(u*27+i),y+8+(H-16)*(.5+.47*cs(u*41+i*2.7)),4,ice,'none'))+mSide('pV = nRT',[['温度',num(T,1)+' K'],['压强',p+' kPa'],['体积',num(V)+' L',sea]])+cFoot('活塞的位移与体积变化成正比'),[['物质的量','1 mol'],['温度',num(T,1)+' K'],['摩尔体积',num(V)+' L/mol']])
});
C('dilution','稀释时什么保持不变',0,'conc','固定初始体积100 mL，不损失溶质。加入水后，蓝点数目保持不变，分布的空间增大。','把体积变为原来的4倍，浓度、溶质总量和曲线高度怎样变化？','c=n/V。体积变为4倍，浓度为原来的1/4，溶质总量不变。图中横轴表示额外增加的溶液体积。',[cp('起始浓度',.1,1,.1,.5,'mol/L'),cp('最终体积',150,500,50,400,'mL')],([a,b],u)=>{
 let t=(b-100)*u,V=t+100,n=a*.1;
 return CF(cCup(48,37,179,200,V/550,'#d6f0fd')+seq(20,i=>dot(64+(i*129)%146+4*sn(i+u*tau),230-(V/550*200-12)*(.52+.48*cs(i*2+u*tau)),4,ice,'none'))+
 txt(135,28,num(V,1)+' mL')+cLineChart(x=>100*a/(100+x),u,a,b-100,'浓度 / (mol/L)','体积增量 / mL',ice,305,58,245,151)+cFoot('c₁V₁ = c₂V₂'),[['溶质 n',num(n,3)+' mol'],['总体积',num(V,1)+' mL'],['当前浓度',num(a*100/V,4)+' mol/L']])
});
C('ratio','寻找限量反应物',0,'ratio','模型反应 2A+B→C。橙色每次使用两份，蓝色每次使用一份，绿色是已生成的 C。每一份等于1 mol。','保持 B 不变，逐次增加 A。哪一步之后再加 A 也不再提高理论产量？','两者恰好按2∶1时全部消耗。理论生成量等于 n(A)/2 与 n(B) 中较小的值。',[cp('A 初始量',2,12,2,8,'mol'),cp('B 初始量',1,8,1,5,'mol')],([a,b],u)=>{
 let M=Math.min(a/2,b),z=Math.floor(M*u+1e-9);
 return CF(cHead('2 A  +  B  →  C')+[a-2*z,b-z,z].map((n,i)=>txt(112+192*i,71,['A','B','C'][i],navy,20)+rect(31+i*192,82,161,151,'#ffffffbb','#acc5dc',13,1.4)+seq(n,j=>dot(65+i*192+j%4*31,118+Math.floor(j/4)*40,11,[fire,ice,sea][i]))).join('')+cFoot(a===2*b?'两种恰好完全反应':a<2*b?'A 先耗尽':'B 先耗尽'),[['A 剩余',a-2*z],['B 剩余',b-z],['C 已生成',z],['C 上限',M+' mol']])
});
C('iron','铁的三种价态',1,'iron','一次只观察一种理想转化。移动的亮点代表电子的转移，方向由始末氧化数决定。','将起点从 Fe 改成 Fe²⁺，终点均为 Fe³⁺。每摩尔铁转移的电子量有何不同？','从0价到+3价失3 mol 电子，从+2价到+3价只失1 mol。这里只做价态记账，不表示具体反应必能一步发生。',[cp('起点 1铁 2亚铁 3铁离子',1,3,1,2),cp('终点编号',1,3,1,3)],([a,b],u)=>{
 let z=[0,0,2,3],delta=z[b]-z[a],names=['','Fe','Fe²⁺','Fe³⁺'];
 return CF(cHead('铁元素的氧化数变化')+cCircle(123,139,50,['', '#b6c5d7','#a9e7d3','#f8c475'][a],names[a],21)+cCircle(482,139,50,['','#b6c5d7','#a9e7d3','#f8c475'][b],names[b],21)+arr(194,140,410,140,navy,2.4)+seq(Math.abs(delta),i=>cCircle(205+190*(delta>0?u:1-u),74+24*i,11,'#ffe1a9','−'))+txt(307,212,delta>0?'失电子 · 氧化':delta<0?'得电子 · 还原':'价态不变',cv,18)+cFoot('只追踪铁元素，不画出其他反应物'),[['初始价态',z[a]],['最终价态',z[b]],['每 mol 铁转移',Math.abs(delta)+' mol e⁻']])
});
C('aluminate','铝盐沉淀的生成与溶解',1,'al','持续向铝盐中加入强碱。按先完全沉淀再溶解的分段计量模型，纵轴表示 Al(OH)₃ 的物质的量。','把加碱量拖到铝离子的3倍和4倍，分别观察沉淀。','每摩尔 Al³⁺ 消耗3 mol OH⁻ 形成沉淀，继续加入1 mol OH⁻ 可变成 [Al(OH)₄]⁻。实际边界受平衡影响。',[cp('Al³⁺ 初始量',1,6,1,3,'mmol')],([a],u)=>{
 let b=5*a*u,f=v=>Math.max(0,Math.min(v/3,4*a-v)),n=f(b);
 return CF(cCup(57,44,168,186,.75,'#bed9f1')+seq(Math.round(n*10),i=>dot(71+i%10*15.4,221-11*Math.floor(i/10),5.7,'white','#8fa9c5',.9))+
 txt(141,28,b<3*a?'沉淀增多':b<4*a?'沉淀溶解':'碱过量')+cLineChart(f,u,a,5*a,'沉淀 / mmol','OH⁻ / mmol',cv)+cFoot('按分段模型忽略水解和溶解平衡'),[['加入 OH⁻',num(b)+' mmol'],['沉淀量',num(n)+' mmol'],['最大沉淀量',a+' mmol']])
});
C('alloy','金属层滑移与合金',1,'metals','左边是尺寸相近的原子排列，右边是含不同尺寸原子的模型。通过施加同样的滑移趋势，比较层错动。','增加橙色原子示意的尺寸差，右边的整层还能一样容易地移动吗？','不同尺寸的原子引起局部畸变，可以阻碍滑移。这是固溶强化的示意，不能把图上的位移量当成材料硬度。',[cp('尺寸差示意',0,3,1,2)],([n],u)=>{
 let s=sn(pi*u);
 return CF([0,1].map(k=>{let dx=k*293;return txt(158+dx,32,k?'固溶合金示意':'纯金属示意')+arr(95+dx,59,196+dx,59,fire)+seq(5,i=>seq(8,j=>{let f=k&&((i*7+j*11)%13===2),r=12+(f?n*.9:0);return dot(dx+38+j*29+(i%2)*14+(i<2?27*s/(1+k*n):0),94+i*28+(k?n*sn(i+j):0),r,f&&n?cTone[0]:cTone[1],navy,1.1)}))}).join('')+cFoot('局部晶格畸变 · 非定量模型'),[['外加趋势',num(s*100,0)+'%'],['原子尺寸',n?'存在差异':'相同'],['示意机制',n?'滑移受阻':'易整层滑移']])
});
function cShell(z){
 return [Math.min(2,z),Math.min(8,Math.max(0,z-2)),Math.min(8,Math.max(0,z-10)),Math.max(0,z-18)].filter(Boolean)
}
C('shell','前 20 号元素的电子层',3,'table','按原子序数观察中性原子的分层排布。点用于计数，圆圈是能层示意，不是电子实际运行路线。','比较原子序数8、10、11和19，什么时候要多画一层？','前20号元素中，3、11、19号开始占据新一层。由元素周期表可知它们位于同一列，均有1个最外层电子。',[cp('原子序数 Z',1,20,1,11)],([z],u)=>{
 let levels=cShell(z),X=194,Y=145;
 return CF(levels.map((n,i)=>dot(X,Y,35+26*i,'none',Mgray,1.6)+seq(n,j=>{let a=tau*j/n+u*pi*.5+i*.57;return dot(X+(35+26*i)*cs(a),Y+(35+26*i)*sn(a),5.8,i===levels.length-1?fire:ice,'white',1.4)})).join('')+cCircle(X,Y,23,navy,'')+txt(X,Y+5,'+'+z,'white',16)+
 mSide(cElements[z-1].sym+' · '+cElements[z-1].name,[['电子总数',z],['分层排布',levels.join(' · '),cv],['最外层电子',levels.at(-1),fire]]),[['原子序数',z],['占用能层',levels.length],['最外层',levels.at(-1)+' 个']])
});
C('trend','同周期的第一电离能',3,'periodicity','按原子序数逐个比较第二或第三周期元素。柱高表示从气态基态原子移去第一个电子所需的能量，数据为近似值。','找出两处比前一个元素低的柱子。为什么氮高于氧、镁高于铝？','进入新的 p 亚层，以及半满 p 亚层之后开始配对，都可能导致局部下降。各周期的总体上升趋势中包含例外。',[cp('周期',2,3,1,3)],([row],u)=>{
 let v=row===2?[520,900,801,1086,1402,1314,1681,2081]:[496,738,578,787,1012,1000,1251,1521],k=cStep(u,8),names=cElements.slice(row===2?2:10,row===2?10:18).map(x=>x.sym);
 return CF(cHead('第一电离能 / (kJ·mol⁻¹)')+mSeries(v,8,names,v.map((a,i)=>i===k?fire:i>0&&a<v[i-1]?cv:ice),215,56)+cFoot('橙色为当前元素，紫色提示局部下降'),[['当前元素',names[k]],['电离能',v[k]+' kJ/mol'],['比上一个',k?num(v[k]-v[k-1],0):'—']])
});
C('bonds','从单键到三键',3,'covalent','比较乙烷、乙烯和乙炔的局部碳碳键。蓝色表示沿核间轴的 σ 成键区，橙色和紫色表示 π 重叠的不同方向。','把碳碳单键改为三键，σ 键的数目改变吗？','两碳之间始终有1根 σ 键。双键另有1根 π 键，三键另有2根彼此垂直的 π 键，图中将两个方向投影到平面。',[cp('碳碳键级',1,3,1,2)],([b],u)=>{
 let dx=101-12*b;
 function region(y,rot,col){return `<ellipse cx="307" cy="${y}" rx="${dx+20}" ry="23" fill="${col}" stroke="${col}" fill-opacity="${.22+.16*sn(tau*u)}" stroke-width="2" transform="rotate(${rot} 307 135)"/>`}
 return CF(cHead(['','乙烷　C–C','乙烯　C=C','乙炔　C≡C'][b])+region(135,0,ice)+(b>1?region(89,0,fire)+region(181,0,fire):'')+(b===3?region(89,48,cv)+region(181,48,cv):'')+line(307-dx,135,307+dx,135,navy,2.5)+cCircle(307-dx,135,22,'white','C',19)+cCircle(307+dx,135,22,'white','C',19)+cFoot('重叠区域为概念示意，氢原子未画出'),[['σ 键',1],['π 键',b-1],['近似键长',[0,154,134,120][b]+' pm']])
});
C('states','硫和氮的氧化数阶梯',1,'sulfur','在常见化合物之间按氧化数排序。高亮格随进度变化，进度表示查阅顺序，不代表真实一步反应。','试比较从 SO₂ 变到硫酸根、从 NO₂ 变到 NO，各需得失多少个电子？','比较每个元素原子在始末状态的氧化数。硫从+4升到+6，失2个电子。氮从+4降到+2，得2个电子。',[cp('1 硫 · 2 氮',1,2,1,1)],([a],u)=>{
 let list=a===1?[['S²⁻',-2],['S',0],['SO₂',4],['SO₄²⁻',6]]:[['NH₃',-3],['N₂',0],['NO',2],['NO₂',4],['NO₃⁻',5]],i=cStep(u,list.length),sgn=v=>(v>0?'+':'')+v;
 return CF(cHead('向右升价 · 每个原子失电子')+arr(57,227,556,227,navy)+list.map(([label,z],j)=>{let x=85+442*j/(list.length-1),y=166-14*z;return line(x,y+15,x,225,Mgray,1.5,'4 5')+cTag(x,y,label,j===i?fire:navy,83)+txt(x,251,sgn(z),j===i?fire:navy,16)}).join(''),[['当前微粒',list[i][0]],['中心元素氧化数',sgn(list[i][1])],['与单质的价差',Math.abs(list[i][1])]])
});
C('orbital','轨道方框与洪特规则',3,'config','按箭头表示一个电子的自旋方向。动画逐步填入前18号元素基态电子，终点对应所选原子。','把原子序数设为8。为什么 2p 的第四个电子此时才开始配对？','三个等能 p 轨道先各单占且自旋平行，然后另一自旋的电子入轨配对。泡利原理限定每个轨道最多两个电子。',[cp('目标原子序数',1,18,1,8)],([z],u)=>{
 let n=Math.floor(z*u+1e-9),unpaired=0,start=0;
 let graph=[['1s',1],['2s',1],['2p',3],['3s',1],['3p',3]].map(([name,m],i)=>{
  let y=242-i*49,k=cClamp(n-start,0,2*m);start+=2*m;
  return txt(122,y+4,name)+seq(m,j=>{
   let x=173+j*74,up=j<k,down=j+m<k;if(up&&!down)unpaired++;
   return rect(x,y-20,62,38,'#fff',navy,5,1.5)+(up?arr(x+19,y+10,x+19,y-12,ice,2.4):'')+(down?arr(x+43,y-12,x+43,y+10,fire,2.4):'')
  })+txt(433,y+4,k+' / '+(2*m),cg,14)
 }).join('');
 return CF(arr(73,257,73,25,navy)+txt(38,145,'能量',navy,13)+graph+txt(526,115,'目标')+txt(526,154,cElements[z-1].sym,cv,25),[['已排电子',n+' / '+z],['当前单占',unpaired],['目标元素',cElements[z-1].name]])
});
C('spectrum','原子发光与特征谱线',3,'spectra','对照氢、钠和汞的部分可见谱线。虚线扫描可见光区，标注离它最近的谱线。亮度和颜色仅作示意。','试比较蓝紫光和红光。哪种光子对应的能级差更大？','E=hc/λ，波长短的光子能量更大。元素辨认要比对多条谱线，图中仅选代表峰，不用于精密光谱测量。',[cp('1 氢 · 2 钠 · 3 汞',1,3,1,1)],([k],u)=>{
 let v=[null,[410.2,434.0,486.1,656.3],[589,589.6],[404.7,435.8,546.1,577,579.1]][k],x=380+370*u,X=d=>60+(d-380)*490/370,l=v.reduce((b,a)=>Math.abs(a-x)<Math.abs(b-x)?a:b);
 return CF(cHead(['','氢的部分谱线','钠的黄色双线','汞的部分谱线'][k])+rect(49,68,512,120,'#162b49',navy,12)+v.map(w=>line(X(w),79,X(w),178,`hsl(${Math.max(0,265-(w-395)*1.04)} 100% 68%)`,k===2?1:3)).join('')+
 line(X(x),59,X(x),196,'#9bacc2',1.7,'4 4')+[400,500,600,700].map(m=>txt(X(m),215,m,cg,14)).join('')+cFoot('波长 / nm　·　选择与扫描线最近的代表谱线'),[['扫描位置',num(x,1)+' nm'],['最近谱线',l+' nm'],['对应光子能量',num(1240/l,3)+' eV']])
});
C('energy','反应前后的能量差',2,'enthalpy','固定反应物相对能量100，调节生成物相对能量。两横线高度差表示焓变，横轴只作过程示意。','让终点从低于起点变成高于起点，观察焓变的正负。','生成物焓减反应物焓，终点较低时 ΔH＜0，体系放热。生成物比反应物高时，体系吸热。',[cp('生成物能量',20,180,5,45,'kJ/mol')],([b],u)=>{
 const Y=x=>253-x*1.17,y=Y(b),a=Y(100),k=cClamp((u-.3)/.4);
 return CF(arr(55,251,55,21)+txt(141,24,'焓 / (kJ/mol)',navy,14)+line(82,a,205,a,ice,4)+line(397,y,535,y,sea,4)+line(205,a,397,y,Mgray,1.7,'3 5')+arr(347,a,347,y,fire)+txt(135,a-15,'反应物 100')+txt(464,y-14,'生成物 '+b)+dot(205+192*k,a+(y-a)*k,6,fire)+cFoot('只比较始末态，虚线不表示实际能垒'),[['焓变',b-100+' kJ/mol'],['热效应',b<100?'放热':b>100?'吸热':'焓变为零']])
});
C('hess','盖斯定律与能量台阶',2,'hess','从 A 到 C 可以经过 B，也可以直接到达。左侧按两步变化，右侧把相同起点与终点直接比较。','固定首尾状态，改变中间态 B 的焓。总焓变会改变吗？','ΔH₁+ΔH₂=(Hᴮ−Hᴬ)+(Hᶜ−Hᴮ)=Hᶜ−Hᴬ。中间态的焓抵消，得到相同净热效应。',[cp('中间态 B',20,150,5,125),cp('终态 C',20,150,5,50)],([b,c],u)=>{
 const Y=h=>253-1.36*h,f=u<.5?100+2*u*(b-100):b+(u-.5)*2*(c-b);
 return CF(cHead('参考焓值 · kJ/mol')+line(74,Y(100),305,Y(b),ice,3)+line(305,Y(b),535,Y(c),ice,3)+line(74,Y(100),535,Y(c),sea,2.6,'7 6')+
 [[74,100,'A'],[305,b,'B'],[535,c,'C']].map(([x,h,s])=>dot(x,Y(h),6,navy)+txt(x,Y(h)-15,s+'  '+h)).join('')+dot(74+461*u,Y(f),7,fire)+dot(74+461*u,Y(100+u*(c-100)),6,sea)+cFoot('橙点沿两步路径，绿点直接比较首尾'),[['第一步',b-100],['第二步',c-b],['总焓变',c-100+' kJ/mol']])
});
C('barrier','活化能与催化作用',2,'bondenergy','两条路径从相同的反应物出发，终点相同。橙色是未催化路径，绿色表示较低的能垒。纵坐标为相对能量。','让能垒降低一些。始末态高度差与正逆活化能分别怎样变化？','在本单峰模型中，催化路径正、逆势垒同量下降，二者之差仍是 ΔH。真实催化过程可能有多个中间体。',[cp('原正向活化能',70,130,5,95,'kJ/mol'),cp('降低量',10,50,5,35,'kJ/mol')],([e,k],u)=>{
 const f=(x,h)=>x<=.5?80+h*(1-cs(tau*x))/2:40+(40+h)*(1-cs(tau*(x-.5)+pi))/2,Y=y=>250-y*.97,X=x=>65+484*x;
 return CF(cHead('能量 / (kJ/mol)')+arr(45,247,45,32)+[e,e-k].map((r,i)=>pathD(curveD(t=>[X(t),Y(f(t,r))],100),i?sea:fire,3)+dot(X(u),Y(f(u,r)),5.5,i?sea:fire,'white')).join('')+txt(80,202,'起点 80')+txt(517,235,'终点 40')+cFoot('横轴为反应进程，曲线为示意'),[['新正向能垒',e-k],['新逆向能垒',e-k+40],['焓变','−40 kJ/mol']])
});
C('rate','浓度曲线与瞬时速率',2,'kinetics','采用恒容一级反应 A→B，初始 B 为0。蓝线表示 [A]，绿线表示 [B]，橙色短线是 A 曲线的切线。','把初浓度加倍而保持 k 相同，初速与半衰期各怎样改变？','初速等于 k[A]₀，会加倍。一级过程半衰期为 ln2/k，与初浓度无关。该结论只适用于所设模型。',[cp('初浓度',.2,1.5,.1,1,'mol/L'),cp('速率常数 k',.05,.6,.05,.3,'s⁻¹')],([a,k],u)=>{
 const f=t=>Math.exp(-k*t),T=12,t=T*u,X=x=>64+474*x/T,Y=y=>227-162*y,z=f(t),p=Math.max(t-.95,0),q=Math.min(t+.95,T);
 return CF(cHead('A → B　·　浓度随时间变化')+arr(64,227,564,227)+arr(64,227,64,46)+[v=>f(v),v=>1-f(v)].map((fn,i)=>pathD(curveD(x=>[X(x*T),Y(fn(x*T))]),i?sea:ice,3)+dot(X(t),Y(fn(t)),6,i?sea:ice,'white')).join('')+
 line(X(p),Y(z-k*z*(p-t)),X(q),Y(z-k*z*(q-t)),fire,3)+txt(40,70,a,navy,13)+txt(518,62,'B',sea,15)+txt(80,50,'A',ice,15)+cFoot('0 至 12 s，恒容模型'),[['时间',num(t)+' s'],['[A]',num(a*z,3)],['[B]',num(a*(1-z),3)],['速率',num(a*k*z,4)+' mol/(L·s)']])
});
C('collision','有效碰撞的两个条件',2,'collision','两粒子的反应部位以亮点标记。简化模型规定碰撞能量达到阈值50且取向合适才发生反应。','先把相对能量设为80，再切换取向。为什么高能碰撞也可能无效？','反应部位朝向不合适，即使能量足够也可能无法形成新键。阈值和取向只作定性演示，数值不对应具体物质。',[cp('相对能量',10,100,5,65),cp('取向 1合适 2错开',1,2,1,1)],([e,d],u)=>{
 const ok=e>=50&&d===1,k=ok?Math.min(1,2*u):1-Math.abs(2*u-1),x=88+k*180,X=610-x;
 return CF(cHead('能量与方向同时决定示意结果')+(ok&&u>=.5?line(x,147,X,147,navy,10):'')+
 cCircle(x,147,35,cTone[1],'A',20)+cCircle(X,147,35,cTone[0],'B',20)+dot(x+32,147,7,'#fff281')+dot(X+(d===1?-32:32),147,7,'#fff281')+txt(305,230,u<.5?'相互靠近':ok?'形成新连接':'未发生反应',ok?sea:fire,18),[['能量门槛',e>=50?'达到':'未达到'],['取向',d===1?'合适':'错开'],['预测',ok?'有效碰撞':'无效碰撞']])
});
C('equilibrium','正逆速率和动态平衡',2,'equilibrium','恒容可逆一级模型 A⇌B，总浓度为1。初始全为 A，正向速率常数是逆向的2倍。催化倍率同时放大两者。','调大催化倍率，最终 B 的比例、接近平衡的快慢分别怎样变化？','比例不变，B 的平衡分数为2/3。催化后两向都加快，达到同一接近平衡程度所需时间缩短。平衡时双向速率仍不为零。',[cp('催化倍率',1,5,.5,1)],([k],u)=>{
 const t=u*15,B=t=>(2/3)*(1-Math.exp(-.6*k*t)),b=B(t),A=1-b,X=v=>63+460*v,Y=v=>218-166*v;
 const vf=t=>.4*k*(1-B(t)),vr=t=>.2*k*B(t);
 return CF(txt(175,27,'● 正向速率',ice)+txt(413,27,'● 逆向速率',fire)+arr(63,218,547,218)+arr(63,218,63,42)+
 [vf,vr].map((f,i)=>pathD(curveD(z=>[X(z),Y(f(z*15)/(.4*k))]),i?fire:ice,3)+dot(X(u),Y(f(t)/(.4*k)),5,i?fire:ice,'white')).join('')+txt(40,57,num(.4*k),navy,12)+mBar(64,237,460*A,11,ice)+mBar(64+460*A,237,460*b,11,fire)+cFoot('下方色条表示 A、B 的比例 · 纵轴随倍率调整'),[['时间',num(t)+' s'],['正向速率',num(vf(t),4)],['逆向速率',num(vr(t),4)],['B 占比',num(b*100,2)+'%']])
});
C('quotient','浓度商与平衡方向',2,'constant','恒容模型 A⇌B，A、B 总浓度为1，K=[B]/[A]。橙点从反应前的浓度商移向平衡常数。','改变初始 B 占比，找到正向和逆向的分界。','若 Q＜K，净反应生成 B，反之则生成 A。Q=K 时已平衡。这里沿组成变化路径插值，不代表真实用时。',[cp('平衡常数 K',1,8,.5,2),cp('初始 B 占比',10,90,5,25,'%')],([K,p],u)=>{
 let b=p/100,end=K/(1+K),v=b+(end-b)*u,Q=v/(1-v),q0=b/(1-b);
 return CF(cHead('A ⇌ B　　Q = [B] / [A]')+line(57,114,543,114,cg,2)+seq(10,i=>txt(57+54*i,139,i,navy,13))+line(57+54*K,65,57+54*K,117,sea,3)+txt(57+54*K,55,'K',sea)+dot(57+54*Q,114,8,fire)+mBar(57,184,(1-v)*486,25,ice)+mBar(57+(1-v)*486,184,v*486,25,cv)+txt(179,238,'A',ice)+txt(436,238,'B',cv)+cFoot('当前 '+(Math.abs(Q-K)<1e-8?'已平衡':Q<K?'净反应向右':'净反应向左')),[['初始 Q',cnum(q0)],['当前 Q',cnum(Q)],['K',K],['B 占比',num(100*v,1)+'%']])
});
C('extent','三段式中的物质的量',2,'extent','2 L 恒容体系，A+B⇌2C。从只有 A、B 开始推进到指定反应进度，C 的增量是 A 消耗量的两倍。','把终点放在限制物完全消耗的位置，还能继续按原方向推进吗？','不能越过计量上限。实际可逆反应平衡一般早于这一上限。示意只展示物料守恒，不把终点视为平衡点。',[cp('A 起始量',1,6,1,3,'mol'),cp('B 起始量',1,6,1,2,'mol'),cp('占计量上限',10,100,5,75,'%')],([a,b,r],u)=>{
 let n=Math.min(a,b)*r*u/100,t=[['阶段','A','B','C'],['起始',a,b,0],['变化',num(-n),num(-n),'+'+num(2*n)],['当前',num(a-n),num(b-n),num(2*n)]];
 return CF(cHead('A + B ⇌ 2C')+t.map((row,i)=>row.map((z,j)=>rect(53+126*j,46+i*48,120,43,i===3?'#d6f5e8':'#fff','#a8beda',5,1)+txt(113+j*126,73+i*48,z,i===2?cv:navy)).join('')).join('')+cFoot('各物质的量以 mol 计，进度 x = '+num(n,3)+' mol'),[['A 转化率',num(100*n/a,1)+'%'],['B 转化率',num(100*n/b,1)+'%'],['C 浓度',cnum(n)+' mol/L']])
});
C('free','焓变、熵变与方向',2,'entropy','在给定范围内取 ΔH、ΔS 不变。温度由200 K 变化到800 K，绿线为 ΔG=ΔH−TΔS，横线为零值。','ΔH 与 ΔS 都为正时，升温会怎样影响反应的自发趋势？','升温后 −TΔS 更负，可能使 ΔG 从正变负。判断当下反应方向要使用相应组成的自由能变化，不能据此推断快慢。',[cp('ΔH',-60,60,10,40,'kJ/mol'),cp('ΔS',-150,150,10,100,'J/(mol·K)')],([h,s],u)=>{
 let T=200+600*u,F=t=>h-(200+600*t)*s/1000,z=F(u),r=Math.max(10,Math.abs(F(0)),Math.abs(F(1)));
 return CF(plot(77,59,441,166,F,u,'T','ΔG / (kJ/mol)',-r*1.1,r*1.1,sea)+txt(77,247,'200 K',navy,14)+txt(518,247,'800 K',navy,14)+cFoot('在题设条件下，ΔG < 0 表示正向自发'),[['温度',num(T,1)+' K'],['TΔS',num(T*s/1000)+' kJ/mol'],['ΔG',num(z)+' kJ/mol'],['方向',Math.abs(z)<1e-7?'平衡':z<0?'正向':'逆向']])
});
C('weak','稀释一元弱酸',2,'weak','弱酸 HA 初始浓度0.10 mol/L，逐渐加水。忽略水自偶电离，按 Kₐ=x²/(c−x) 解出氢离子浓度 x。','稀释后为什么电离百分数升高，pH 也升高？','稀释促进弱酸电离，但总体积增加得更多。[H⁺] 下降，pH 增大。图中比例同时由浓度和电离常数决定。',[cp('pKₐ',3,6,.5,5),cp('最终稀释倍数',2,100,1,50)],([p,d],u)=>{
 let K=10**(-p),F=x=>.10/(1+(d-1)*x),X=x=>(Math.sqrt(K*K+4*K*F(x))-K)/2,f=X(u)/F(u);
 return CF(cHead('HA ⇌ H⁺ + A⁻')+cCup(44,64,165,151,.7,'#d7e5fd')+cTag(128,118,'HA',navy,63)+cTag(92,178,'H⁺',fire,43)+cTag(162,178,'A⁻',sea,43)+cLineChart(t=>X(t)/F(t)*100,u,1.1*X(1)/F(1)*100,1,'电离度 / %','稀释进度',cv,297,74,252,134)+cFoot('溶液物种示意 · 不按实际比例绘制'),[['稀释倍数',num(.10/F(u),1)],['电离度',num(f*100,2)+'%'],['[H⁺]',X(u).toExponential(2)],['pH',cnum(-Math.log10(X(u)))]])
});
function cBTB(ph){
 let a=cClamp((ph-6)/1.6),c=a<.5?[255,209,64]:[68,183,111],d=a<.5?[68,183,111]:[61,130,224],v=a<.5?2*a:2*a-1;
 return 'rgb('+c.map((z,i)=>Math.round(z+(d[i]-z)*v)).join(',')+')'
}
C('ph','pH 标尺与酸碱性',2,'ph','改变 pKw 和 pH，比较 [H⁺] 与 [OH⁻]。标尺中性位置由 pKw 决定，溶液颜色仅示意酸碱关系。','把 pKw 调到12，pH=6 时溶液是什么性质？','两离子浓度均为10⁻⁶ mol/L，溶液中性。pH=7 对应中性只适用于 pKw=14 等相应条件。',[cp('pKw',12,14,.5,14),cp('目标 pH',0,14,.5,9)],([kw,p],u)=>{
 let ph=p*u,x=kw/2,y=kw-ph;
 return CF(cHead('pH + pOH = pKw')+seq(140,i=>mBar(56+i*3.55,97,3.7,40,cBTB(6.8+(i/10-x)*.45)))+seq(15,i=>txt(56+i*35.5,158,i,navy,12))+line(56+x*35.5,82,56+x*35.5,139,navy,2.5)+txt(56+x*35.5,68,'中性点 '+x)+arr(56+35.5*ph,201,56+35.5*ph,164,fire,3)+txt(293,245,Math.abs(ph-x)<1e-8?'中性':ph<x?'酸性':'碱性',navy,22),[['pH',num(ph)],['pOH',num(y)],['[H⁺] mol/L',(10**(-ph)).toExponential(2)],['[OH⁻] mol/L',(10**(-y)).toExponential(2)]])
});
function cNeutralPH(V,A,B,v){
 const diff=(A*V-B*v)/(V+v),h=(Math.abs(diff)+Math.hypot(diff,2e-7))/2;
 return diff>=0?-Math.log10(h):14+Math.log10(h)
}
function cTitrationGraph(V,A,B,v,limit,exam=false){
 const X=t=>47+372*t/limit,Y=p=>201-12.1*p,f=x=>cNeutralPH(V,A,B,x),eq=V*A/B,pt=cClamp(v,0,limit);
 let xs=times(141,i=>limit*i/140).concat([0,.00001,.0001,.001,.01,.05,.1,.5,1].flatMap(d=>[eq-d,eq+d])).filter(x=>x>=0&&x<=limit).sort((a,b)=>a-b);
 return arr(47,201,437,201)+arr(47,201,47,17)+txt(23,18,'pH',navy,13)+
 [0,2,4,7,10,12,14].map(p=>line(47,Y(p),417,Y(p),p===7?sea:'#c3d4eb',1.2,'4 4')+txt(34,Y(p)+5,p,navy,13)).join('')+
 seq(5,i=>txt(X(limit*i/4),218,num(limit*i/4,1),navy,13))+
 line(X(eq),Y(7),X(eq),201,sea,1.6,'3 4')+pathD('M'+xs.map(x=>[X(x),Y(f(x))].join(' ')).join(' L'),cv,2.6)+dot(X(eq),Y(7),4.7,sea,'white',1)+
 (!exam?dot(X(pt),Y(f(pt)),6,fire,'white',1.5):'')+txt(251,238,'NaOH 体积 / mL',navy,14)
}
C('titrate','酸碱滴定与 pH 突跃',2,'titration','25 ℃，用 NaOH 滴定20.00 mL 一元强酸。曲线计入水的电离，忽略活度与混合体积效应。颜色近似表示溴百里酚蓝的变化。','把进度拖到50%，再前后微调。等量点附近，为什么一滴就会显著变色？','临近等量点，剩余的 H⁺ 或 OH⁻ 很少，少量滴定液就能让过量离子改变。模型中等量点为 pH 7，指示剂在约 pH 6.0～7.6 内由黄经绿变蓝。',[cp('酸浓度',.05,.2,.01,.1,'mol/L'),cp('碱浓度',.05,.2,.01,.1,'mol/L')],([a,b],u)=>{
 const eq=20*a/b,v=2*eq*u,ph=cNeutralPH(20,a,b,v),h=2.8*v/eq;
 return CF(`<g transform="translate(157 15)scale(.94)">${cTitrationGraph(20,a,b,v,2*eq)}</g>`+
 rect(76,18,19,74,'#c1e2fb',navy,4)+line(85,92,85,105)+line(71,94,101,94,navy,4)+dot(85,112+26*(u*16%1),3.9,ice,'none')+
 cCup(30,141,114,85,.46+h/21,cBTB(ph))+txt(86,252,'pH '+num(ph,2),navy,16)+cFoot('绿点为等量点，橙点为当前状态',284),[['已加碱',num(v,3)+' mL'],['等量体积',num(eq,3)+' mL'],['pH',num(ph,3)],['指示剂',ph<6?'黄色':ph>7.6?'蓝色':'变色区']])
});
C('hydrolysis','弱酸盐的水解',2,'hydro','25 ℃，一元弱酸的钠盐溶于水。设初始浓度为0.10 mol/L，忽略水自身电离对总 OH⁻ 浓度的直接贡献。','保持稀释倍数不变，增大原酸的 pKₐ，比较盐溶液的碱性。','Kₕ=Kw/Kₐ，原酸越弱，共轭碱的水解趋势越大。稀释常使水解比例上升，但碱性减弱。',[cp('原酸 pKₐ',4,9,.5,5),cp('终点稀释倍数',1,30,1,15)],([a,d],u)=>{
 const k=10**(a-14),c=.1/(1+(d-1)*u),v=2*k*c/(Math.sqrt(k*k+4*k*c)+k),p=14+Math.log10(v);
 return CF(cHead('A⁻ + H₂O ⇌ HA + OH⁻')+cCup(62,53,200,177,.53+.37*u,'#d9ecfc')+cMotion(94,144,5,4,20,u,[cTone[0],cTone[2]],5,32,21)+
 mSide('稀释与水解',[['水解常数',k.toExponential(1)],['盐浓度',num(c,4)+' mol/L',ice],['溶液 pH',num(p,3),cv]])+cFoot('固定温度下的近似平衡模型'),[['盐浓度',c.toExponential(2)],['[OH⁻]',v.toExponential(2)],['水解率',num(100*v/c,4)+'%']])
});
C('ksp','同离子效应与溶解度',2,'ksp','难溶盐 AB(s) 与 A⁺、B⁻ 平衡，Ksp 取 10⁻⁸。保持体积恒定，逐渐增加外加同离子 B⁻ 浓度，体系中始终有过量固体。','把外加 B⁻ 调高，观察纵轴上的 A⁺ 平衡浓度与离子积。','若 s=[A⁺]，则 s(s+c)=Ksp。外加 B⁻ 越多，s 越小，离子积仍等于溶度积。',[cp('外加 B⁻ 终浓度',.1,2,.1,.8,'mmol/L')],([b],u)=>{
 const s=x=>.02/(x+Math.sqrt(x*x+.04)),x=u*b;
 return CF(cCup(43,45,163,183,.8)+cMotion(65,99,5,4,Math.max(1,Math.ceil(145*s(x))),u,[fire],5,26,22)+seq(19,i=>dot(56+i%10*15,217-12*Math.floor(i/10),5,'white',cg,1))+cLineChart(s,u,.1,b,'溶解度 / (mmol/L)','外加 B⁻ / (mmol/L)',cv,286,55,258,157)+cFoot('图中橙点示意 A⁺，白色为固体'),[['[A⁺] mmol/L',num(s(x),5)],['[B⁻] mmol/L',num(x+s(x),5)],['离子积 (mol/L)²','1 × 10⁻⁸']])
});
C('cell','锌铜原电池',2,'cell','理想双液原电池中，负极锌溶解，正极析出铜。橙点是外电路的电子，盐桥里显示阴、阳离子迁移的方向。','同一时刻，左右两边金属质量的变化大小相等吗？','每转移2 mol 电子，消耗1 mol Zn 并形成1 mol Cu。按中学近似原子量65和64，质量变化绝对值不等。',[cp('最终电子转移量',.02,.2,.02,.1,'mol')],([n],u)=>{
 let z=u*n,x=32-60*z,w=24+60*z;
 return CF(cCup(34,104,190,128,.79,'#d5edf9')+cCup(374,104,190,128,.79,'#a6d3fa')+
 cElectrons(u,49,122,472)+line(122,49,122,82)+line(472,49,472,82)+rect(122-x/2,79,x,129,'#aebccb')+rect(472-w/2,79,w,129,'#da8560')+
 pathD('M188 164V88H411V164',navy,18)+pathD('M188 164V88H411V164','#e7defe',13)+arr(292,88,215,88,cv,2.7)+arr(310,88,387,88,sea,2.7)+
 txt(234,116,'阴离子 ←',cv,13)+txt(366,116,'→ 阳离子',sea,13)+txt(299,159,'盐桥',navy)+txt(121,254,'Zn 负极 · 氧化')+txt(471,254,'Cu 正极 · 还原'),
 [['电子',num(z,3)+' mol'],['锌失去',num(65*z/2,3)+' g'],['铜得到',num(64*z/2,3)+' g']])
});
C('electrolysis','电镀铜的质量变化',2,'electrolysis','模型中铜作阳极，待镀片作阴极。两极反应均只涉及 Cu²⁺ 与 Cu，电流效率100%，F 取96500 C/mol，Cu 取64。','若总电量相同，改变电流和时间的组合，镀层质量会改变吗？','n(Cu)=It/(2F)，电量相同则理论质量相等。铜阳极补充 Cu²⁺，与阴极的消耗相抵。镀层厚度仅为示意。',[cp('电流',.5,5,.5,2,'A'),cp('总时间',1,60,1,30,'min')],([I,t],u)=>{
 let Q=I*t*60*u,d=Q/96500*32,w=Q/18000*18;
 return CF(cCup(112,91,389,145,.8,'#bedfff')+pathD('M178 113V48H431V113')+rect(249,25,114,45,'#fff')+txt(306,53,'+  电源  −')+
 rect(153+w/2,86,50-w,131,'#df936d')+rect(415-w/2,86,32+w,131,'#ca7048')+rect(415,86,32,120,'#9babcc')+seq(6,i=>cCircle(228+((i*31+u*158)%155),144+i%2*41,15,'#e7f4ff','Cu²⁺',10))+
 txt(177,265,'铜阳极')+txt(433,265,'镀件阴极'),[['已用时间',num(t*u)+' min'],['总电量',num(Q,1)+' C'],['沉积质量',num(d,4)+' g']])
});
C('corrosion','划痕处的金属腐蚀',2,'corrosion','在有电接触的含氧中性水膜下，比较铁板表面镀锌或镀铜后出现划痕的情形。锈斑仅标示趋势。','将镀层换成铜，哪一部分更容易作为阳极失去电子？','锌比铁活泼，破损时锌可先氧化。若镀层为铜，划痕处的铁更易被氧化。实际腐蚀还受温度、盐度等影响。',[cp('镀层 1锌 2铜',1,2,1,1)],([k],u)=>{
 let zinc=k===1,c=zinc?'#83b4d6':'#e3936c';
 return CF(cHead(zinc?'锌先氧化，裸露铁受保护':'裸露铁作阳极，腐蚀倾向增大')+
 pathD('M55 156Q146 59 280 79T551 156Z','#86b5d9',1.7,'#c8e7f9')+rect(55,157,495,69,'#bdc8d8')+
 rect(55,137,197,20,c)+rect(361,137,189,20,c)+txt(148,123,zinc?'镀锌':'镀铜')+txt(301,150,'划痕',navy,14)+
 seq(Math.floor(18*u),i=>dot((zinc?216:302)+25*cs(21*i),(zinc?141:161)+6*sn(i),3,zinc?cv:'#b25322','none'))+
 arr(zinc?213:302,180,zinc?302:213,180,navy)+txt(260,207,'电子方向',navy,13)+txt(478,202,'铁基体')+cFoot('金属层与划痕剖面 · 不按真实速率绘制'),[['阳极',zinc?'Zn':'Fe'],['划痕处',zinc?'阴极保护':'较易氧化'],['受电子物质','O₂']])
});
// 静态结构在三维空间投影，按相机深度绘制球与键。
function cCamera(u,angle,r,x=213,y=143){
 const a=tau*u+.3,b=radians(angle);
 return ([i,j,k])=>{let t=i*sn(a)+j*cs(a);return [x+r*(i*cs(a)-j*sn(a)),y+r*(t*sn(b)-k*cs(b)),t*cs(b)+k*sn(b)]}
}
function cBall(x,y,r,c,label=''){
 return dot(x,y,r,c,navy,1.7)+dot(x-r*.33,y-r*.4,r*.27,'#ffffff77','none')+(label?txt(x,y+r*.22,label,c===navy?'white':navy,Math.min(17,r*.82)):'')
}
function cShape(model,u,tilt){
 let [name,center,outer,ang,dirs,col]=model,cam=cCamera(u,tilt,92,194,146),items=dirs.map(coord=>cam(coord));
 let bits=items.map(([x,y,z])=>{
 const d=Math.hypot(x-194,y-146),t=z>0?Math.min(1,23/Math.max(d,.01)):0,A=194+t*(x-194),B=146+t*(y-146);
 return [z,line(A,B,x,y,navy,9)+line(A,B,x,y,'#b4c9de',5)+cBall(x,y,17,col,outer)]
 });
 bits.push([0,cBall(194,146,25,center==='O'?'#fc8f78':center==='N'?'#83adff':'#d6c3fb',center)]);
 const front=bits.sort((a,b)=>a[0]-b[0]).map(x=>x[1]).join('');
 return front
}
const ctet=1/Math.sqrt(3),ctilt=cp('观察仰角',-60,60,5,20,'°');
function cTripod(angle){let z=-Math.sqrt(Math.max(0,(cs(radians(angle))+.5)/1.5)),r=Math.sqrt(1-z*z);return times(3,i=>[r*cs(tau*i/3),r*sn(tau*i/3),z])}
const cStructures=[
 ['甲烷 CH₄','C','H',109.47,[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]].map(p=>p.map(v=>v*ctet)),'#fff','正四面体','sp³',0],
 ['氨 NH₃','N','H',107,cTripod(107),'#fff','三角锥形','sp³',1],
 ['水 H₂O','O','H',104.5,[[-sn(radians(52.25)),0,-cs(radians(52.25))],[sn(radians(52.25)),0,-cs(radians(52.25))]],'#fff','V 形','sp³',2],
 ['二氧化碳 CO₂','C','O',180,[[-1,0,0],[1,0,0]],'#ff9984','直线形','sp',0],
 ['三氟化硼 BF₃','B','F',120,cTripod(120),'#8ae1c1','平面三角形','sp²',0]
];
C('molecule','旋转分子球棍模型',3,'shape','调节分子编号，依次查看甲烷、氨、水、二氧化碳与三氟化硼。连杆表示成键方向，未区分键级。进度条控制旋转。','依次选择 1、2、3。中心原子电子域数相同，为什么分子构型与键角不同？','甲烷、氨和水的中心原子都有4个电子域，孤电子对依次为0、1、2对。分子构型只看原子位置。空间旋转不会改变真实键角。',[cp('分子编号',1,5,1,1),ctilt],([n,h],u)=>{
 let m=cStructures[n-1];return CF(cShape(m,u,h)+mSide(m[0],[['构型',m[6],cv],['近似键角',m[3]+'°',sea],['中心原子杂化',m[7]]])+cFoot('进度控制转动视角 · 球的半径为示意'),[['成键方向',m[4].length],['中心孤电子对',m[8]],['电子域',m[4].length+m[8]]])
});
C('polarity','键偶极如何抵消',3,'polar','中心原子与两个相同外围原子连接，假定两个键偶极长度都是1。橙色箭头合成为绿色箭头。','把键角从104.5°调到180°，合向量怎样变化？','净偶极大小为 2cos(θ/2)，直线形且两端相同的理想模型下相互抵消。实际分子也可能有其他电子分布贡献。',[cp('终点键角',60,180,.5,180,'°')],([a],u)=>{
 const angle=60+u*(a-60),x=108*sn(radians(angle/2)),y=108*cs(radians(angle/2)),k=2*y/108;
 return CF([-1,1].map(s=>line(263+s*x,231-y,263,231-2*y,Mgray,1.6,'4 5')+arr(263,231,263+s*x,231-y,fire,4)+dot(263+s*x,231-y,11,'#ffba8b')).join('')+arr(263,231,263,231-y*2,sea,4.5)+dot(263,231,14,'#b2c8ff')+txt(480,111,'净偶极',sea)+txt(480,152,num(k,3),sea,24)+cFoot('等大键偶极的矢量和'),[['夹角',num(angle,1)+'°'],['净偶极大小',num(k,3)],['判断',k<1e-8?'抵消':'未抵消']])
});
C('hbond','水分子间的氢键',3,'hydrogen','实线表示分子内的 O–H 共价键，虚线表示可能形成的氢键。用距离和取向比较两种情形，未计算真实键能。','让供体上的 O–H 朝向另一个分子的氧，再把它转开。两类相互作用分别有什么变化？','氢键有方向性与距离要求。分子转动或分开可以破坏氢键，分子内部的 O–H 键并不因此断裂。',[cp('偏转上限',0,90,5,55,'°'),cp('相对间距',1,2,.1,1.1)],([a,d],u)=>{
 let θ=a*sn(pi*u),b=radians(θ),x=152+149*d,y=147,w=48;
 function water(X,Y,phi){return [phi,phi-radians(104.5)].map(ang=>line(X,Y,X+w*cs(ang),Y+w*sn(ang),navy,5)+cBall(X+w*cs(ang),Y+w*sn(ang),13,'white','H')).join('')+cBall(X,Y,21,'#ff9984','O')}
 const ok=θ<28&&d<1.5;
 return CF(cHead('O–H ··· O')+(ok?line(152+w*cs(b),y+w*sn(b),x,y,sea,3,'4 6'):'')+water(152,y,b)+water(x,y,radians(64))+cFoot(ok?'方向与间距有利于形成氢键':'当前取向或间距不利于形成氢键'),[['水分子',2],['分子内 O–H 键',4],['示意偏转角',num(θ,1)+'°']])
});
C('complexion','配位数与中心离子',3,'complex','蓝球为中心离子，周围为单齿配体的配位原子。比较线形、平面正方形和正八面体环境。模型仅表示几何关系。','若六个配位位置由三只双齿配体占据，配位数是多少？','仍为6。配位数按直接参与配位的原子数统计。单齿和多齿配体的个数与配位数关系不同。',[cp('配位数',2,6,2,6),ctilt],([n,h],u)=>{
 const loc=[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]].slice(0,n);
 return CF(cShape(['','M','L',0,loc,'#86d9bd'],u,h)+mSide('配位环境',[['配体类型','单齿配体'],['配位数',n,sea],['所示构型',n===2?'直线形':n===4?'平面正方形':'正八面体',cv]])+cFoot('M 表示中心，L 表示配位原子'),[['配体数目',n],['配位数',n],['配位键',n]])
});
function cCubeModel(mode,u,h,ionic=false){
 const p=cCamera(u,h,64,206,145),corners=times(8,i=>[(i&1)?1:-1,(i&2)?1:-1,(i&4)?1:-1]),points=[],edges=[];
 const point=(v,color)=>{let [x,y,z]=p(v);points.push([z,cBall(x,y,ionic?10.3:10.8,color)])};
 for(let i=0;i<8;i++){
  point(corners[i],cTone[1]);
  for(let j of [1,2,4])if(!(i&j)){
   let a=corners[i],b=corners[i+j];
   edges.push(line(...p(a).slice(0,2),...p(b).slice(0,2),'#587599',1.8));
   if(ionic&&mode===3)point(a.map((v,k)=>(v+b[k])/2),cTone[0])
  }
 }
 if(mode===2||ionic)point([0,0,0],cTone[0]);
 if(mode===3)for(let dir of [-1,1])for(let axis=0;axis<3;axis++)point([0,1,2].map(i=>i===axis?dir:0),ionic?cTone[1]:cTone[2]);
 return edges.join('')+points.sort((a,b)=>a[0]-b[0]).map(v=>v[1]).join('')
}
C('crystal','立方晶胞的共享计数',3,'crystal','依次切换简单立方、体心立方、面心立方。各色小球表示同一种原子处在不同位置。拖动时间轴观察被遮住的位置。','面心立方共画出14个球，为什么只对应4个原子？','顶点由8个晶胞共享，6个面心各由2个共享，8×1/8+6×1/2=4。颜色只提示位置。',[cp('晶胞 1简单 2体心 3面心',1,3,1,3),ctilt],([n,h],u)=>{
 return CF(cCubeModel(n,u,h)+mSide(['','简单立方','体心立方','面心立方'][n],[['顶点贡献','8 × 1/8',ice],['其他位置',n===1?'无':n===2?'1 × 1':'6 × 1/2',sea],['均摊合计',[0,1,2,4][n],cv]]),[['顶点数',8],['面心数',n===3?6:0],['体心数',n===2?1:0],['有效原子数',[0,1,2,4][n]]])
});
C('lattice','离子晶体与最近邻',3,'ioniccrystal','选择 CsCl 型或 NaCl 型的常规立方晶胞。蓝色与橙色分别表示两种离子，大小不表示实际半径。','两者阴阳离子比都是1∶1，配位数相同吗？','CsCl 型体心最近的异号离子在8个顶点。NaCl 型体心最近的异号离子在6个面心。配位数不能只从化学式判断。',[cp('结构 1氯化铯 2氯化钠',1,2,1,2),ctilt],([n,h],u)=>{
 let k=n===1?1:4;
 return CF(cCubeModel(n+1,u,h,true)+mSide(n===1?'CsCl 型':'NaCl 型',[['橙色离子均摊',k,fire],['蓝色离子均摊',k,ice],['异号离子配位数',n===1?8:6,sea]]),[['组成比','1 ∶ 1'],['每胞化学式单位',k],['配位数',n===1?8:6]])
});
C('chain','烷烃碳链与端点计数',4,'naming','观察直链烷烃的折线骨架，进度条依次标出每个碳。末端为 CH₃，内部为 CH₂。这里采用平面投影。','把主链由4个碳变为6个碳，氢原子多了几个？','每增加一个内部碳，净增加一个 CH₂。两个端点都是 CH₃，合计含氢数为 6+2(n−2)=2n+2。',[cp('碳原子数 n',2,8,1,5)],([n],u)=>{
 let k=cStep(u,n),X=i=>305+(i-(n-1)/2)*68,Y=i=>140+(i%2?29:-29);
 return CF(cHead('直链烷烃 · '+cShow('C'+n+'H'+(2*n+2)))+seq(n-1,i=>line(X(i),Y(i),X(i+1),Y(i+1),navy,3))+
 seq(n,i=>cCircle(X(i),Y(i),20,i===k?'#ffcc83':'#fff','C',17)+txt(X(i),Y(i)+(i%2?48:-35),i===0||i===n-1?'CH₃':'CH₂',i===k?fire:navy,15))+
 cFoot('高亮第 '+(k+1)+' 个碳，按从左到右编号'),[['折线段数',n-1],['总碳数',n],['氢原子数',2*n+2],['当前碳连接的氢',k===0||k===n-1?3:2]])
});
C('isomer','戊烷的三种骨架',4,'isomer','相同分子式 C₅H₁₂ 有三种不同碳骨架。依次查看正戊烷、异戊烷与新戊烷，亮点依次标记相同氢环境所在的碳。','哪种骨架只有一种等效氢？每换一次旋转视角会多一种异构体吗？','新戊烷有四个等价甲基，12个氢等效。简单旋转不会改变连接方式。不同取代位置的判断要排除对称重复。',[cp('骨架编号',1,3,1,2)],([k],u)=>{
 let pos=[null,[[77,167],[187,99],[297,167],[407,99],[517,167]],[[138,165],[246,105],[354,165],[462,105],[246,45]],[[302,147],[207,147],[397,147],[302,61],[302,230]]][k],edges=[null,[[0,1],[1,2],[2,3],[3,4]],[[0,1],[1,2],[2,3],[1,4]],[[0,1],[0,2],[0,3],[0,4]]][k],env=[null,[0,1,2,1,0],[0,1,2,3,0],[-1,0,0,0,0]][k],n=Math.max(...env)+1,j=cStep(u,n);
 return CF(txt(80,32,['','正戊烷','异戊烷','新戊烷'][k],cv)+edges.map(([a,b])=>line(...pos[a],...pos[b],navy,3.1)).join('')+pos.map((p,i)=>{let h=4-edges.filter(e=>e.includes(i)).length;return cCircle(...p,25,env[i]===j?'#ffcc7d':'#fff',h===0?'C':h===1?'CH':'CH'+cSub(h),15)}).join('')+cFoot('高亮同环境的含氢碳 · 只比较构造'),[['分子式','C₅H₁₂'],['最长碳链',6-k],['等效氢类别',n]])
});
C('addition','碳碳多键与加成',4,'alkenes','只用结构卡片比较乙烯、乙炔完全加氢前后的连接变化。进度表示计量步骤，不描述实际机理。','让初始结构从双键变为三键。每个分子完全饱和时多需要几分子 H₂？','乙烯消耗1分子 H₂，乙炔消耗2分子 H₂。碳骨架保留，每增加2个氢，碳碳键级减少1。',[cp('初始键级',2,3,1,3)],([b],u)=>{
 let n=cStep(u,b),j=b-n,h=4-j;
 return CF(cHead('当前结构 · '+['','乙烷','乙烯','乙炔'][j])+
 seq(j,i=>line(235,145+(i-(j-1)/2)*11,375,145+(i-(j-1)/2)*11,navy,3))+
 [235,375].map((x,k)=>seq(h,i=>{let a=(i-(h-1)*.5)*1.12,X=x+86*cs(a)*(k?1:-1),Y=145+86*sn(a);return line(x,145,X,Y,navy,2)+cCircle(X,Y,14,i>=4-b?'#ffe4b2':'white','H')})+cBall(x,145,22,'#c7d5ec','C')).join('')+cFoot('橙色 H 标示相对初始状态增加的氢'),[['当前键级',j],['并入 H₂',n+' 份'],['当前氢数',2*h]])
});
C('aromatic','苯环的对称性与取代位置',4,'aromatic','固定一号碳上的取代基 X，让另一个 X 移到不同的碳上。旋转整个六边形，观察两点之间的最少边数。','把第二个取代基放到第2位与第6位，能否算成两种构造？','两位置关于经过1、4号位的轴对称，都是邻位。同种二取代苯有邻、间、对三种位置关系。',[cp('第二个 X 的位次',2,6,1,3)],([k],u)=>{
 let a=i=>u*tau+i*pi/3-pi/2,X=(i,r=78)=>305+cs(a(i))*r,Y=(i,r=78)=>145+sn(a(i))*r,d=Math.min(k-1,7-k);
 return CF(seq(6,i=>line(X(i),Y(i),X(i+1),Y(i+1),navy,3))+dot(305,145,44,'none',cv,3)+seq(6,i=>
 ((i===0||i===k-1)?line(X(i),Y(i),X(i,120),Y(i,120),fire,3)+cCircle(X(i,120),Y(i,120),14,'#ffd18e','X'):'')+cCircle(X(i),Y(i),12,'white',i+1,13))+
 txt(92,101,'两个取代基')+txt(92,138,['','邻位','间位','对位'][d],fire,23)+txt(513,142,'离域 π 键',cv,14),[['位置',`1，${k}`],['最短边数',d],['构造关系',['','邻位','间位','对位'][d]]])
});
C('group','含氧与含氮官能团',4,'functional','切换结构，观察高亮部位连接的基团。彩色框用于标记整体官能团。','对照羧基和酯基。与中心羰基碳相连的单键氧，另一侧连 H 还是碳？','羧基是 –COOH，酯基常连另一碳基团。醛、酮则看羰基碳是否连 H，酰胺基的特征是 –C(=O)–N–。',[cp('结构编号',1,8,1,1)],([n],u)=>{
 let [a,b,c,t,f]=[
 ['CH₃CH₂','OH','','乙醇','醇羟基'],['C₆H₅','OH','','苯酚','酚羟基'],['CH₃','CHO','','乙醛','醛基'],['CH₃','C(=O)','CH₃','丙酮','酮羰基'],['CH₃','COOH','','乙酸','羧基'],['CH₃','C(=O)O','C₂H₅','乙酸乙酯','酯基'],['CH₃','NH₂','','甲胺','氨基'],['CH₃','CONH₂','','乙酰胺','酰胺基']][n-1];
 return CF(cHead(t,42)+txt(163,142,a,navy,22)+line(210,134,242,134)+rect(246,105,118,55,'#fde5bf',fire,12)+txt(305,141,b,navy,22)+(c?line(364,134,394,134)+txt(435,142,c,navy,22):'')+arr(305,207+8*cs(tau*u),305,169,fire)+txt(305,241,f,cv,19),[['示例',t],['高亮结构',b],['官能团',f]])
});
C('ester','酯化与水解的物料关系',4,'acidester','乙酸、乙醇各1 mol，起始不含水和酯。用反应进度跟踪四种物质的量，不预设实际平衡转化率。','若反应物各剩0.4 mol，酯和水各增加多少？观察物质的量之和。','按1∶1∶1∶1变化，酯和水各增加0.6 mol，总物质的量不变。反应进度缩回时可观察逆向计量。',[cp('模拟转化上限',20,100,5,70,'%')],([d],u)=>{
 let n=u*d/100;return CF(cHead('乙酸 + 乙醇 ⇌ 乙酸乙酯 + 水')+mSeries([1-n,1-n,n,n],4,['乙酸','乙醇','乙酸乙酯','水'],[ice,ice,fire,sea],205,62,1)+cFoot('蓝色为反应物 · 单位 mol'),[['转化率',num(100*n)+'%'],['产酯量',num(n)+' mol'],['酯质量',num(88*n)+' g'],['总量','2 mol']])
});
C('nmr','核磁共振氢谱简图',4,'analysis','比较乙醇、二甲醚和乙醛的简化氢谱。忽略自旋耦合裂分与交换。峰位置为典型示意，积分数用数字标出。','乙醇和二甲醚的分子式相同，如何从信号组数区分？','乙醇有三类氢，积分约为3∶2∶1。二甲醚的氢等效，只有一组信号。比较氢数应看积分面积。',[cp('1乙醇 2二甲醚 3乙醛',1,3,1,1)],([n],u)=>{
 let [label,a]=[['CH₃CH₂OH',[[1.2,3,'CH₃'],[2.4,1,'OH'],[3.7,2,'CH₂']]],['CH₃OCH₃',[[3.3,6,'两组 CH₃']]],['CH₃CHO',[[2.2,3,'CH₃'],[9.7,1,'CHO']]]][n-1],X=v=>560-50*v,k=cStep(u,a.length);
 return CF(cHead(label)+line(48,224,572,224)+seq(11,i=>txt(X(i),244,i,navy,12))+a.map(([v,h],i)=>{let x=X(v),H=21*h+15;return pathD(`M${x-15} 224Q${x-3} 222 ${x} ${224-H}Q${x+3} 222 ${x+15} 224`,i===k?fire:ice,2.5)+txt(x,202-H,h+' H',navy,14)}).join('')+cFoot('化学位移 δ / ppm · 从左向右递减'),[['信号组数',a.length],['选中氢环境',a[k][2]],['积分相对值',a[k][1]]])
});
C('organicmap','两条线索推断酯的来源',4,'organicpath','按乙酸乙酯的结构，从酯基逆推醇与酸，再核对碳原子守恒。动画突出两个来源的结构片段。','试把目标换成丙酸甲酯。分子式是否改变，酸、醇来源怎样变化？','两者同为 C₄H₈O₂。乙酸乙酯的碳分配为2+2，丙酸甲酯为3+1。仅凭相对分子质量不能区分。',[cp('1乙酸乙酯 2丙酸甲酯',1,2,1,1)],([n],u)=>{
 let a=n===1?'CH₃CO':'C₂H₅CO',b=n===1?'OC₂H₅':'OCH₃',d=42+132*cClamp((u-.1)*1.6);
 return CF(cHead(n===1?'乙酸乙酯':'丙酸甲酯')+cTag(304-d,96,a,cv,80)+cTag(306+d,96,b,sea,80)+(u>.55?arr(131,124,131,180,cv)+arr(479,124,479,180,sea)+cTag(131,208,a+'OH',cv)+cTag(479,208,b.slice(1)+'OH',sea):'')+txt(305,151,'拆分并补回水',navy,15)+cFoot('紫色来自酸 · 绿色来自醇'),[['酸的碳数',n+1],['醇的碳数',3-n],['总碳数',4]])
});
C('biomol','大分子与组成单元',4,'nutrient','观察多糖、多肽、核酸三种链状结构示意。不同颜色代表不同单元类型，只表示教材中的连接关系。','若一条没有支链的链条有8个结构单元，相邻单元之间有多少处连接？','n 个单元首尾相接而不成环，有 n−1 处连接。三类高分子连接单元的结构不同。',[cp('1多糖 2多肽 3核酸',1,3,1,1),cp('单元数',3,8,1,6)],([k,n],u)=>{
 let x=i=>305+60*(i-(n-1)/2),y=i=>142+23*sn(i*2+tau*u),lab=['','葡萄糖残基','氨基酸残基','核苷酸残基'][k];
 return CF(cHead(['','淀粉局部','一条多肽链','核酸局部'][k])+seq(n-1,i=>line(x(i),y(i),x(i+1),y(i+1),navy,4))+
 seq(n,i=>cCircle(x(i),y(i),21,k===1?cTone[2]:cTone[(i+2*k)%4],k===1?'糖':k===2?'肽':'核',14))+
 txt(305,219,lab,cv,17)+cFoot('只表示主链连接数，不表示真实构象'),[['单元数',n],['连接数',n-1],['结构单元',lab]])
});
C('peptide','链式缩合与水分子计数',4,'protein','每当两个单元通过一个缩合键相连，就计入一份水。只讨论首尾相连、无支链、不成环的情况。','改变单元数，观察末端数量。若额外首尾成环，脱水数会增加多少？','直链 n 个单元只有 n−1 处连接，若再通过一次脱水首尾成环会增加一份水。这里只按题设计量。',[cp('单元数 n',2,8,1,6)],([n],u)=>{
 let z=Math.floor((n-1)*u+1e-8),x=i=>305+65*(i-(n-1)/2);
 return CF(cHead('直链缩合的计数模型')+seq(z,i=>line(x(i),121,x(i+1),121,fire,5)+cTag(x(i)+32,202,'H₂O',ice,47))+
 seq(n,i=>cCircle(x(i),121,22,i<=z?cTone[2]:'white',i+1))+cFoot('橙色是已形成的连接 · 蓝色为相应的水分子'),[['初始单元',n],['已形成键',z],['已脱去水',z],['最终水分子数',n-1]])
});
C('polymer','乙烯与丙烯的加聚',4,'polymer','每个单体的双键改为单键后，与相邻单元连接。模型画出局部片段，质量计算忽略端基。','对相同聚合度，聚乙烯和聚丙烯的平均相对分子质量是否相同？','加聚保留所有单体原子，重复单元相对质量分别为28和42。聚合度相同时，聚丙烯平均相对分子质量约为聚乙烯的1.5倍。',[cp('1乙烯 2丙烯',1,2,1,1),cp('平均聚合度',100,2000,100,500)],([k,n],u)=>{
 const m=k===1?28:42,j=Math.floor(4*u);
 return CF(cHead(k===1?'乙烯 → 聚乙烯':'丙烯 → 聚丙烯')+seq(4,i=>{
  let x=77+i*132,y=124,on=i<j;
  return (i>0&&on?line(x-68,y,x,y,fire,3):'')+
  line(x,y,x+64,y,navy,2.5)+(on?'':line(x,y+7,x+64,y+7,navy,2.5))+cTag(x,y,'CH₂',ice,53)+cTag(x+64,y,k===1?'CH₂':'CH',ice,49)+(k===2?line(x+64,y+17,x+64,175,navy)+cTag(x+64,192,'CH₃',sea,54):'')
 })+cFoot('局部 4 个单体 · 橙线是新形成的连接'),[['重复单元相对质量',m],['平均聚合度',n],['估计平均相对质量',m*n]])
});
C('measure','滴定管刻度与液面',5,'reading','局部放大滴定管。上方数值小，向下递增。初读固定为10.00 mL，视线与透明凹液面最低点齐平。','把进度拖到末端，比较读数与实际放出体积，为什么两者不同？','放出体积等于终读数减初读数，初读不一定为0。最小分度0.1 mL 的滴定管按规定估读至0.01 mL。',[cp('终读数',10,12,.01,11.45,'mL')],([v],u)=>{
 let V=10+(v-10)*u,y=36+(V-10)*108;
 return CF(rect(155,16,98,258,'#ffffffe6',navy,4)+pathD(`M157 ${y-10}Q204 ${y+10} 251 ${y-10}V272H157Z`,ice,1.7,'#8fc7eb77')+seq(21,i=>line(i%5?132:115,36+10.8*i,155,36+10.8*i,navy,1.4)+(i%5?'':txt(92,41+10.8*i,(10+i*.1).toFixed(1),navy,14)))+
 line(169,y,340,y,fire,1.8,'5 3')+arr(337,y,248,y,fire,2)+txt(465,78,'弯月面最低点')+txt(462,126,V.toFixed(2)+' mL',cv,23)+txt(462,189,'最小分度 0.1 mL',cg,15),[['初读','10.00 mL'],['当前读数',V.toFixed(2)+' mL'],['放出体积',(V-10).toFixed(2)+' mL']])
});
C('separate','过滤与洗涤',5,'filter','左边显示滤器截留固体，蓝点代表滤饼中可溶杂质。右边用理想比例模型比较多次洗涤后的剩余量。','每次洗掉80%的可溶杂质，洗涤两次后会剩下多少？','每次剩下20%，两次后为原来的4%。多次洗涤还可能损失少量产品，模型中暂时忽略这种损失。',[cp('每次去除比例',20,90,10,80,'%'),cp('总洗涤次数',1,5,1,3)],([p,n],u)=>{
 let k=Math.floor(u*n+1e-8),r=(1-p/100)**k;
 return CF(pathD('M56 51H270L176 151V174H151V151Z',navy,2.5,'#e0f1fa')+pathD('M86 79L163 148L240 79',ice,2,'#fff')+
 seq(15,i=>{let j=Math.floor((Math.sqrt(8*i+1)-1)/2);return dot(163+(i-j*(j+1)/2-j/2)*19,135-j*13,6,'#eac47d',navy,1)})+
 cMotion(137,59,4,3,Math.round(12*r),u,[ice],3.8,17,16)+cCup(97,194,134,62,.2+.5*u)+dot(163,174+(u*9%1)*42,3.9,ice,'none')+mSide('可溶杂质',[['初始','100 mg'],['已洗涤',k+' 次'],['当前残留',num(100*r,4)+' mg',sea]]),[['洗涤次数',k],['残留量',num(100*r,4)+' mg'],['累计去除率',num((1-r)*100,3)+'%']])
});
C('solubility','降温与析晶',5,'recrystal','假设100 g 水中某盐的溶解度 S=20+0.8T，T 为摄氏温度。由80 ℃缓慢冷却，忽略蒸发，只析出无水晶体。','什么时候杯底才会出现晶体？如果溶质质量只有30 g，冷却到20 ℃会析出吗？','溶质质量超过该温度能溶的上限才有晶体析出。20 ℃ 时 S=36，因此30 g 仍可全溶。此为假想盐的教学数据。',[cp('溶质质量',20,80,5,70,'g'),cp('最终温度',0,60,5,15,'℃')],([m,end],u)=>{
 let T=80-(80-end)*u,s=20+.8*T,v=Math.max(0,m-s),X=t=>292+3.1*t,Y=y=>225-y*1.9;
 return CF(cCup(43,51,183,176,.85,'#cae7fc')+seq(Math.round(v*.7),i=>{let x=58+16*(i%10),y=218-12*Math.floor(i/10);return pathD(`M${x-6} ${y}l6-7 6 7-6 6Z`,cv,1.1,'#eae1ff')})+
 txt(133,38,num(T,1)+' ℃')+arr(292,225,563,225)+arr(292,225,292,35)+line(292,Y(m),540,Y(m),fire,1.8,'4 4')+line(292,Y(20),540,Y(84),ice,3)+dot(X(T),Y(s),6,sea)+txt(434,32,'溶解度 / (g/100 g 水)',navy,14)+txt(423,247,'温度 0 至 80 ℃',navy,14)+cFoot('橙色虚线为总溶质，蓝线为溶解度'),[['溶解上限',num(s)+' g'],['已溶',num(Math.min(m,s))+' g'],['析出固体',num(v)+' g']])
});
C('partition','分次萃取的效率',5,'extract','起始水相100 mL，含溶质100 mg。把同一总量的萃取剂平均分成 n 份依次使用。每次充分平衡后单独取出有机相。','固定 K 与总用量，把次数由1调为3。相同溶剂总量下，水中的残留量怎样变化？','每次剩余比例为 100/(100+K·V单次)，连续 n 次取这个数的 n 次幂。假设两相不互溶且溶质形态不变。',[cp('分配系数 K',.5,5,.5,2),cp('萃取剂总量',50,200,25,100,'mL'),cp('次数 n',1,5,1,2)],([K,V,n],u)=>{
 let f=100/(100+K*V/n),z=Math.floor(u*n+1e-8),a=100*f**z;
 return CF(cHead('第 '+z+' 次萃取后 · 质量守恒')+cCup(74,49,181,162,.81,'#c0dfff')+cCup(355,49,181,162,.81,'#efdbff')+cMotion(96,100,8,5,Math.round(a*.4),u,[ice],5,19,21)+cMotion(376,100,8,5,40-Math.round(a*.4),u,[cv],5,19,21)+txt(163,235,'水相残留',ice)+txt(445,235,'有机相累计',cv)+cFoot('点数采用四舍五入，数值按分配比例计算'),[['每次体积',num(V/n)+' mL'],['当前水相',num(a,3)+' mg'],['当前已提取',num(100-a,3)+' mg']])
});
C('chromatography','色带移动与迁移比',5,'chrom','在纸层析的理想模型中，虚线是逐渐升高的溶剂前沿，两种组分从同一起始线出发。','两种组分的迁移比很接近时，最终只看见一个斑点，能否判定为纯物质？','即使两种组分都存在，色斑也可能重合。需在不同分离条件下或配合独立证据复核。',[cp('组分 A 的迁移比',.1,.95,.05,.65),cp('组分 B 的迁移比',.1,.95,.05,.35)],([a,b],u)=>{
 let d=186*Math.sqrt(u),Y=x=>235-d*x;
 return CF(rect(94,20,146,241,'#fff9ed',navy,3)+mBar(96,235-d,142,d+22,'#c5e5fb66')+line(90,235,247,235)+line(91,Y(1),249,Y(1),ice,2,'4 3')+
 txt(301,Math.max(44,Y(1)),'前沿',ice,14)+dot(165,Y(a),11,'#e8764abe','none')+dot(165,Y(b),11,'#7056ccc4','none')+txt(166,281,'共同基线')+
 mSide('迁移比 Rƒ',[['橙色 A',a,fire],['紫色 B',b,cv],['斑点中心距离',num(Math.abs(a-b)*d/18.6)+' cm',sea]]),[['前沿',num(d/18.6)+' cm'],['A 的距离',num(a*d/18.6)+' cm'],['B 的距离',num(b*d/18.6)+' cm']])
});
C('thermal','量热实验与热量损失',5,'calorimeter','100 g 溶液比热容4.2 J/(g·℃)，反应共放热3000 J。模拟能量向溶液、量热器和环境的分配，温升按热容计算。','增加容器热容和热损失后，如果只用溶液吸热来反推反应热，结果怎样？','容器吸收的热和环境得到的热都被漏掉，因此由溶液温升反推的放热量偏低。时间进度只代表已释放的能量比例。',[cp('容器热容',0,150,10,30,'J/℃'),cp('散热比例',0,40,5,10,'%')],([c,p],u)=>{
 let Q=3000*u,T=Q*(1-p/100)/(420+c);
 return CF(cHead('放热过程中的温升记录')+cCup(53,74,165,165,.74,'#ffd2ad')+rect(119,46,26,158,'white',navy,11)+mBar(127,186-T*15,10,T*15,cr)+dot(132,189,9,cr,cr)+txt(198,67,(20+T).toFixed(2)+' ℃')+
 mSide('热量分配',[['溶液吸收',num(T*420,1)+' J',ice],['容器吸收',num(c*T,1)+' J',cv],['环境吸收',num(Q*p/100,1)+' J',fire]])+cFoot('三项之和等于已释放热量'),[['已释放',num(Q)+' J'],['温升',num(T,3)+' ℃'],['仅计溶液的漏算量',num(Q-T*420,1)+' J']])
});

// 周期表按长式分组，镧系、锕系在下方展开。无标准相对原子质量的元素不用于直接估算摩尔质量。
const cElementRows=[
'H 氢 1.008 He 氦 4.003',
'Li 锂 6.94 Be 铍 9.012 B 硼 10.81 C 碳 12.011 N 氮 14.007 O 氧 15.999 F 氟 18.998 Ne 氖 20.180',
'Na 钠 22.990 Mg 镁 24.305 Al 铝 26.982 Si 硅 28.085 P 磷 30.974 S 硫 32.06 Cl 氯 35.45 Ar 氩 39.95',
'K 钾 39.098 Ca 钙 40.078 Sc 钪 44.956 Ti 钛 47.867 V 钒 50.942 Cr 铬 51.996 Mn 锰 54.938 Fe 铁 55.845 Co 钴 58.933 Ni 镍 58.693 Cu 铜 63.546 Zn 锌 65.38 Ga 镓 69.723 Ge 锗 72.63 As 砷 74.922 Se 硒 78.971 Br 溴 79.904 Kr 氪 83.798',
'Rb 铷 85.468 Sr 锶 87.62 Y 钇 88.906 Zr 锆 91.224 Nb 铌 92.906 Mo 钼 95.95 Tc 锝 - Ru 钌 101.07 Rh 铑 102.91 Pd 钯 106.42 Ag 银 107.87 Cd 镉 112.41 In 铟 114.82 Sn 锡 118.71 Sb 锑 121.76 Te 碲 127.60 I 碘 126.90 Xe 氙 131.29',
'Cs 铯 132.91 Ba 钡 137.33 La 镧 138.91 Ce 铈 140.12 Pr 镨 140.91 Nd 钕 144.24 Pm 钷 - Sm 钐 150.36 Eu 铕 151.96 Gd 钆 157.25 Tb 铽 158.93 Dy 镝 162.50 Ho 钬 164.93 Er 铒 167.26 Tm 铥 168.93 Yb 镱 173.05 Lu 镥 174.97 Hf 铪 178.49 Ta 钽 180.95 W 钨 183.84 Re 铼 186.21 Os 锇 190.23 Ir 铱 192.22 Pt 铂 195.08 Au 金 196.97 Hg 汞 200.59 Tl 铊 204.38 Pb 铅 207.2 Bi 铋 208.98 Po 钋 - At 砹 - Rn 氡 -',
'Fr 钫 - Ra 镭 - Ac 锕 - Th 钍 232.04 Pa 镤 231.04 U 铀 238.03 Np 镎 - Pu 钚 - Am 镅 - Cm 锔 - Bk 锫 - Cf 锎 - Es 锿 - Fm 镄 - Md 钔 - No 锘 - Lr 铹 - Rf 𬬻 - Db 𬭊 - Sg 𬭳 - Bh 𬭛 - Hs 𬭶 - Mt 鿏 - Ds 𫟼 - Rg 𬬭 - Cn 鿔 - Nh 鿭 - Fl 𫓧 - Mc 镆 - Lv 𫟷 - Ts 鿬 - Og 鿫 -'
];
const cSchoolMass={H:1,He:4,Li:7,Be:9,B:11,C:12,N:14,O:16,F:19,Ne:20,Na:23,Mg:24,Al:27,Si:28,P:31,S:32,Cl:35.5,Ar:40,K:39,Ca:40,Ti:48,V:51,Cr:52,Mn:55,Fe:56,Co:59,Ni:59,Cu:64,Zn:65,Br:80,Ag:108,I:127,Ba:137,Au:197,Hg:201,Pb:207};
const cBasicStates={H:'+1、−1',Li:'+1',Be:'+2',B:'+3',C:'−4、+2、+4',N:'−3、+2、+3、+4、+5',O:'−2、−1',F:'−1',Na:'+1',Mg:'+2',Al:'+3',Si:'+4、−4',P:'−3、+3、+5',S:'−2、+4、+6',Cl:'−1、+1、+5、+7',K:'+1',Ca:'+2',Ti:'+4',V:'+4、+5',Cr:'+3、+6',Mn:'+2、+4、+7',Fe:'+2、+3',Co:'+2、+3',Ni:'+2',Cu:'+1、+2',Zn:'+2',Br:'−1、+1、+5',Ag:'+1',I:'−1、+5、+7',Ba:'+2',Pb:'+2、+4'};
const cElements=[],cBySymbol=new Map();
cElementRows.forEach((row,p)=>{
 const r=row.split(' ');
 for(let i=0;i<r.length;i+=3){
  let [sym,name,w]=r.slice(i,i+3),z=cElements.length+1,period=p+1,place=i/3+1,f=period>5&&place>2&&place<=17;
  let group=f?0:p===0?place===1?1:18:p<3?place<3?place:place+10:p>=5&&place>=18?place-14:place;
  let family=f?period===6?'镧系':'锕系':group===18?'稀有气体':group===17?'卤素':group===1&&z>1?'碱金属':group===2?'碱土金属':group>=3&&group<=12?'第 3～12 族元素':({13:'硼族',14:'碳族',15:'氮族',16:'氧族'})[group]||'氢元素';
  const e={z,sym,name,period,group,family,weight:w==='-'?null:+w,school:cSchoolMass[sym]??(w==='-'?null:+w),row:f?period+3:period,col:f?place:group,cat:f?'rare':group===18?'noble':group===17?'hal':group>=3&&group<=12?'metal':(group<=2&&z>1)?'alkali':'other'};
  cElements.push(e);cBySymbol.set(sym,e)
 }
});
const cTools=[['elements','元素周期表','LayoutGrid','按名称、符号或原子序数找元素'],['mass','摩尔质量','Calculator','查看元素组成与质量分数'],['balance','方程式配平','ListChecks','检查两边原子数，练习最简系数']];
const cSub=s=>String(s).replace(/[0-9]/g,d=>'₀₁₂₃₄₅₆₇₈₉'[d]);
const cShow=s=>String(s).split('·').map((p,i)=>i?p.replace(/^(\d*)(.*)$/,(_,a,b)=>a+cSub(b)):cSub(p)).join('·');
const cClean=s=>String(s).trim().normalize('NFKC').replace(/\s+/g,'').replace(/[∙⋅•]/g,'·');
const cPrint=(x,d=5)=>Number(x.toFixed(d)).toString();
function cParse(text){
 if(!text||text.length>125||/[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]/.test(text))throw Error('请填写中性物质的化学式，省略电荷、方程式与单位。');
 let formula=cClean(text),sum=Object.create(null);
 const add=(to,from,m=1)=>{for(const [sym,k] of Object.entries(from)){
  let n=(to[sym]||0)+k*m;
  if(!Number.isSafeInteger(n)||n>1000000)throw Error('下标过大，请检查化学式。');
  to[sym]=n
 }};
 if(!formula)throw Error('请先输入化学式。');
 formula.split('·').forEach((segment,j)=>{
  let i=0;
  const digit=()=>{
   let digits=segment.slice(i).match(/^\d+/)?.[0];if(!digits)return 1;
   if(digits.startsWith('0')||Number(digits)>10000)throw Error('下标应为不以零开头的正整数。');
   i+=digits.length;return +digits
  };
  const parse=(depth,end)=>{
   if(depth>8)throw Error('括号嵌套过深。');
   let part=Object.create(null);
   while(i<segment.length&&segment[i]!==end){
    let ch=segment[i];
    if(ch==='('||ch==='['){
     i++;let g=parse(depth+1,ch==='('?')':']');
     add(part,g,digit());continue
    }
    if(ch===')'||ch===']')throw Error('括号不匹配，请核对左右括号。');
    const s=segment.slice(i).match(/^[A-Z][a-z]?/)?.[0];
    if(!s||!cBySymbol.has(s))throw Error('检查元素符号大小写、括号和下标。结晶水前请用中点 · 。');
    i+=s.length;add(part,{[s]:digit()})
   }
   if(!Object.keys(part).length)throw Error('请检查空括号或缺失的化学式。');
   if(end){if(segment[i]!==end)throw Error('缺少右括号 '+end);i++}
   return part
  };
  const m=j?digit():1;
  add(sum,parse(0,''),m)
 });
 return sum
}
function cComposition(formula,precise=false){
 const atoms=cParse(formula),rows=Object.entries(atoms).map(([s,n])=>{
 const e=cBySymbol.get(s),mass=precise?e.weight:e.school;
 if(mass===null)throw Error(e.sym+' 没有表列标准相对原子质量，请按题目指定的核素质量单独计算。');
 return {e,n,mass,sub:n*mass}
 });
 const total=rows.reduce((s,r)=>s+r.sub,0);
 return {rows,total}
}
function cToolStrip(compact=false){
 let k=route().split('/')[1];
 return `<div class="chem-nav ${compact?'compact':''}">${cTools.map(([id,n,ic,desc])=>link('tools/'+id,`<span class="toolpic">${icons(ic,compact?17:21)}</span><div><b>${n}</b>${compact?'':'<small>'+desc+'</small>'}</div>${compact?'':icons('ChevronRight',16)}`,'toolentry te-'+id+(id===k?' current':''))).join('')}</div>`
}
let cSelected=8,cHighlight='all',cKeyword='',cInput='CuSO4·5H2O',cPrecise=false,cEquation='balance-1',cDrafts={};
function cFindElements(val){
 let s=String(val).trim().toLowerCase();
 if(!s)return cElements;
 const exact=cElements.filter(e=>e.name===s||e.sym.toLowerCase()===s||String(e.z)===s);
 return exact.length?exact:cElements.filter(e=>e.family.includes(s)||e.sym.toLowerCase().startsWith(s)||e.name.includes(s))
}
function cElementHead(){
 const e=cElements[cSelected-1],base=e.group?'第 '+e.group+' 族':'内过渡元素';
 const shell=e.z<=20?[Math.min(e.z,2),Math.min(Math.max(e.z-2,0),8),Math.min(Math.max(e.z-10,0),8),Math.max(0,e.z-18)].filter(Boolean).join(' · '):'';
 return `<div class="elementZoom el-${e.cat}"><div class="elementTile"><small>${e.z}</small><b>${e.sym}</b><span>${e.name}</span></div>
 <div class="elementData"><strong>${e.name} · ${e.sym}</strong><p>第 ${e.period} 周期　${base}　${e.family}</p><p>${e.weight===null?'无表列标准相对原子质量':'相对原子质量约 '+e.weight+(e.school!==e.weight?'　常用取值 '+e.school:'')}</p>
 ${cBasicStates[e.sym]?`<p>常见化合价　${cBasicStates[e.sym]}</p>`:''}${shell?`<p>各层电子数　${shell}</p>`:''}</div>
 <div class="elementActions">${e.weight?act('chemUse',icons('Calculator',15)+' 用于计算','btn small secondary',e.sym):''}${link('lesson/table','回顾周期表 '+icons('ArrowRight',14),'textbtn')}</div></div>`
}
function cTable(){
 const chosen=cElements[cSelected-1],matches=new Set(cFindElements(cKeyword).map(e=>e.z));
 return `<div class="periodGrid">${seq(18,i=>`<span class="el-axis" style="grid-column:${i+2};grid-row:1">${i+1}</span>`)}
 ${seq(7,i=>`<span class="el-axis" style="grid-column:1;grid-row:${i+2}">${i+1}</span>`)}
 <div style="grid-column:4;grid-row:7" class="seriescell">57–71</div><div style="grid-column:4;grid-row:8" class="seriescell">89–103</div>
 <div style="grid-column:1 / span 3;grid-row:10" class="el-axis">镧系 57–71</div><div style="grid-column:1 / span 3;grid-row:11" class="el-axis">锕系 89–103</div>
 ${cElements.map(e=>{
 const highlighted=cHighlight==='period'?e.period===chosen.period:cHighlight==='group'?chosen.group?e.group===chosen.group:e.family===chosen.family:cHighlight==='first'?e.z<=20:true;
 return act('chemElement',`<small>${e.z}</small><b>${e.sym}</b><span>${e.name}</span>`,'el el-'+e.cat+(cSelected===e.z?' chosen':'')+(matches.has(e.z)&&highlighted?'':' dim'),e.z,
 `style="grid-column:${e.col+1};grid-row:${e.row+1}" title="${e.z} · ${e.name}（${e.sym}）" aria-label="${e.z} 号元素 ${e.name} ${e.sym}" aria-pressed="${cSelected===e.z}"`)
 }).join('')}</div>`
}
function cElementsPage(){
 return `<section class="panel chemwork"><div class="elementcontrols">${searchBox('chemfind','元素名、符号、原子序数或族名',cKeyword)}
 ${selectBox('chemhighlight','高亮范围',[['all','全部元素'],['period','高亮同周期'],['group','高亮同族或同系'],['first','前 20 号元素']],cHighlight)}</div>
 <div id="elementzoom">${cElementHead()}</div><div id="periodGridBox" class="tablewrap" tabindex="0" aria-label="元素周期表，可横向滚动">${cTable()}</div>
 <p class="muted smalltext">点选元素或搜索符号。第 1～18 列使用现代族编号，镧系和锕系另列。相对原子质量为教学近似值，解题时优先采用题给数据。</p></section>`
}
function cRefreshTable(reveal=false){
 let active=document.activeElement?.dataset?.act==='chemElement';
 const found=cFindElements(cKeyword);
 $('#elementzoom').innerHTML=found.length?cElementHead():'<p class="empty">没有匹配的元素。可以试试 O、氧或 8。</p>';
 $('#periodGridBox').innerHTML=cTable();
 const node=$('#periodGridBox .chosen');
 if(reveal&&found.length&&node){
 const box=$('#periodGridBox'),a=box.getBoundingClientRect(),b=node.getBoundingClientRect();
 if(b.left<a.left||b.right>a.right)box.scrollLeft+=b.left-a.left-box.clientWidth/2+b.width/2
 }
 if(active&&node)node.focus({preventScroll:true})
}
function cMassResult(){
 if(!cInput.trim())return '<p class="muted">输入一个化学式，查看各元素的贡献。</p>';
 try{
  const {rows,total}=cComposition(cInput,cPrecise);
  const data=rows.map(({e,n,mass,sub})=>`<tr><th>${e.sym} · ${e.name}</th><td>${n}</td><td>${mass}</td><td>${cPrint(sub)}</td><td>${cPrint(sub/total*100,2)}%</td></tr>`).join('');
  return `<div class="weightTotal"><div><small>摩尔质量</small><h2>${cPrint(total)} <small>g/mol</small></h2></div><span>${esc(cShow(cClean(cInput)))}</span></div>
  <div class="evalsum">${rows.map(r=>r.n+' × '+r.mass).join(' + ')} = ${cPrint(total)}</div>
  <div class="tablewrap"><table><tr><th>元素</th><th>个数</th><th>相对原子质量</th><th>质量贡献</th><th>质量分数</th></tr>${data}</table></div>
  <p class="muted smalltext">${cPrecise?'采用表列相对原子质量的近似值。':'常见元素采用中学计算常用值，其余使用表列近似值。'}各项已分别舍入，质量分数之和可能略偏离 100%。</p>`
 }catch(e){return `<div role="alert" class="hintbox">${esc(e.message)}</div>`}
}
function cMassPage(){
 return `<section class="panel chemwork"><h2>根据化学式计算摩尔质量</h2>
 <p>输入中性物质的化学式，注意符号大小写。H2O 和 H₂O 都能识别，支持圆括号、方括号及结晶水。</p>
 <div class="elementcontrols"><input type="text" id="chemformula" maxlength="125" autocomplete="off" spellcheck="false" placeholder="例如 Ca(OH)2" aria-label="化学式" value="${esc(cInput)}">
 ${act('middot','插入 ·','btn small secondary')}${selectBox('weightmode','原子质量取值',[['school','中学常用值'],['ref','表列近似值']],cPrecise?'ref':'school')}</div>
 <div class="related-list">${['H2O','Ca(OH)2','(NH4)2SO4','Al2(SO4)3','CuSO4·5H2O','C6H12O6'].map(v=>act('fillchem',cShow(v),'chip',v)).join('')}</div>
 <div id="massresult" aria-live="polite">${cMassResult()}</div>
 ${link('lesson/mass','复习摩尔质量与元素含量 '+icons('ArrowRight',16),'textbtn')}</section>`
}
const cEqLabel=(q,coeff=q.coeff)=>{let i=0;return q.sides.map(row=>row.map(v=>{const k=coeff[i++];return (Number(k)===1?'':String(k||'?'))+cShow(v)}).join(' + ')).join(' → ')};
function cCoeffValues(r,q){let v=(r||'').split(',');return q.coeff.map((a,i)=>v[i]||'')}
function cEqCheck(q,arr){
 const atoms=q.sides.flat().map(v=>cParse(v)),elements=[...new Set(atoms.flatMap(o=>Object.keys(o)))];
 const left=q.sides[0].length,valid=arr.length===atoms.length&&arr.every(x=>/^[1-9]\d{0,2}$/.test(String(x)));
 const compare=elements.map(e=>{
  const count=(start,end)=>arr.slice(start,end).reduce((n,c,i)=>n+(atoms[start+i][e]||0)*(Number(c)||0),0);
  return [e,count(0,left),count(left,arr.length)]
 });
 const equal=valid&&compare.every(([s,l,r])=>l===r);
 return {valid,compare,equal,right:equal&&q.coeff.every((v,i)=>Number(arr[i])===v)}
}
function cEquationFields(q,values,mode,disabled){
 let n=0;
 return `<div class="chem-eq ${mode}" role="group" aria-label="逐项填写最简整数系数">${q.sides.map(side=>side.map(form=>{
 let i=n++,v=values[i];return `<label><input inputmode="numeric" autocomplete="off" maxlength="3" type="text" class="coeffBox" data-position="${i}" placeholder="?" aria-label="第 ${i+1} 项 ${form} 的系数" value="${esc(v)}" ${disabled?'disabled':''}><span>${cShow(form)}</span></label>`
 }).join('<b>+</b>')).join('<b>→</b>')}</div>`
}
function cAtomTable(q,values,preview){
 const {valid,compare,equal,right}=cEqCheck(q,values);
 let bad=compare.filter(([s,a,b])=>a!==b).map(([s])=>s);
 let caption=!valid?'每格填写 1 至 999 的正整数，系数 1 也要填写。':right?'所有元素守恒，已是最简整数比。':equal?'各元素守恒，但所有系数还能同时约分。':'请再核对 '+bad.join('、')+' 的原子数。';
 return `<div class="atomcompare"><strong>${preview?'两边原子数':'本次配平检查'}</strong>
 <div class="atomscores">${compare.map(([name,a,b])=>`<div class="${a===b&&a>0?'atomgood':''}"><b>${name}</b><span>${a} ${a===b?'=':'≠'} ${b}</span></div>`).join('')}</div>
 <p>${caption}</p></div>`
}
function cBalancePage(){
 const bank=questions.filter(q=>q.coeff);
 let q=Q[cEquation]||bank[0],input=cDrafts[q.id]||q.coeff.map(()=>1).join(','),values=cCoeffValues(input,q);
 return `<section class="panel chemwork"><h2>从守恒出发练配平</h2><p>只改化学式前的数字。下方按元素比较反应前后的原子数，练习区不计分，也不会覆盖题库草稿。反应式用于配平，物态和条件从略。</p>
 <div class="balancePick">${selectBox('chooseeq','选择要练习的反应',bank.map((k,i)=>[k.id,pad(i+1)+' · '+T[k.tid].name+' · '+cEqLabel(k,k.coeff.map(()=>1))]),q.id)}</div>
 <div class="balancepad">${cEquationFields(q,values,'practiceCoeff',false)}<div id="balanceproof" aria-live="polite">${cAtomTable(q,values,true)}</div></div>
 <div class="formrow"><div class="group">${act('startcoeff',icons('RotateCcw',16)+' 重试','btn secondary small',q.id)}${act('revealeq','看推导','textbtn',q.id)}</div>${act('nexteq','换一题 '+icons('ArrowRight',16),'btn dark small',q.id)}</div>
 <div id="eqwhy" hidden class="hintbox"><b>${cEqLabel(q)}</b><p>${esc(q.why)}</p></div></section>
 <div class="startpanel"><div>${icons('NotebookPen',25)}<div><h3>独立作答</h3><p>到题库完成配平题，结果将记入化学进度。</p></div></div>${act('chemBank','配平专项 '+icons('ArrowRight',16),'btn secondary')}</div>`
}
function cToolsPage(k='elements'){
 let page=cTools.find(([id])=>id===k);
 if(subject!=='chem'||!page)return errPage();
 return `<div class="wrap page chempage"><div class="crumb">${link('home',icons('ArrowLeft',16)+' 化学首页')}${icons('ChevronRight',14)}学习工具</div>
 ${cToolStrip(true)}${k==='elements'?cElementsPage():k==='mass'?cMassPage():cBalancePage()}</div>`
}
function cQuestionInput(q,r){
 if(q.kind==='化学式'){
  return `<label for="entry" class="entrylabel">化学式或结构简式</label><div class="entrywrap"><input id="entry" spellcheck="false" autocomplete="off" autocapitalize="off" maxlength="90" placeholder="按题意填写，普通数字可作下标" value="${esc(r.text)}" ${r.judged?'disabled':''}><b class="chempre" id="chempre">${esc(cShow(cClean(r.text)))}</b></div><p class="muted smalltext">元素符号区分大小写。若题目要求结构简式，请保留官能团和括号。</p>`
 }
 const a=cCoeffValues(r.text,q);
 return `<div class="entrylabel">配成最简正整数比，包括系数 1</div>${cEquationFields(q,a,'gradedCoeff',r.judged)}
 <p class="muted smalltext">从左到右填写，题中省略了反应条件和物态。</p>${r.judged?cAtomTable(q,a,false):''}`
}
const cIsSpecial=q=>q.kind==='配平'||q.kind==='化学式';
function cAnswer(q){return q.kind==='配平'?cEqLabel(q):q.forms.map(cShow).join(' 或 ')}
function cMark(q,r){
 if(q.kind==='配平'){
  const a=cCoeffValues(r.text,q),z=cEqCheck(q,a);
  if(!z.valid)return {msg:'请完整填写最简正整数系数，包括 1。'};
  return {correct:z.right,response:cEqLabel(q,a)}
 }
 const raw=cClean(r.text);
 if(/[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]/.test(r.text)||/^[–—-]|[–—-]$/.test(raw))return {msg:'请核对化学式，填写中性物质时不带电荷或正负号。'};
 let answer=raw.replace(/([A-Za-z0-9)])[-–—](?=[A-Z(])/g,'$1');
 if(!answer)return {msg:'请填写化学式，注意字母大小写。'};
 if(!/^[A-Za-z0-9()·]+$/.test(answer))return {msg:'请用元素符号、下标数字和括号表示，省略物态和系数。'};
 return {correct:q.forms.includes(answer),response:cShow(answer)}
}
function cWire(el){
 if(el.classList.contains('coeffBox')){
  el.value=el.value.normalize('NFKC').replace(/[^\d]/g,'').slice(0,3);
  let mode=el.closest('.chem-eq'),a=[...mode.querySelectorAll('.coeffBox')].map(n=>n.value);
  if(mode.classList.contains('practiceCoeff')){
   cDrafts[cEquation]=a.join(',');$('#balanceproof').innerHTML=cAtomTable(Q[cEquation],a,true);$('#eqwhy').hidden=true
  }else{
   let {r}=quizRef();if(r.judged)return;r.text=a.some(Boolean)?a.join(','):'';$('#qerror').textContent='';save()
  }
 }
 if(el.id==='entry'&&$('#chempre'))$('#chempre').textContent=cShow(cClean(el.value));
 if(el.id==='chemfind'){
  cKeyword=el.value;const result=cFindElements(cKeyword);
  if(cKeyword&&result.length)cSelected=result[0].z;cRefreshTable(true)
 }
 if(el.id==='chemformula'){cInput=el.value;$('#massresult').innerHTML=cMassResult()}
}
const cActions={
 chemElement:n=>{cSelected=Number(n);cKeyword='';$('#chemfind').value='';cRefreshTable(false)},
 chemUse:v=>{cInput=v;go('tools/mass')},
 fillchem:v=>{cInput=v;$('#chemformula').value=v;$('#massresult').innerHTML=cMassResult()},
 middot:()=>{let el=$('#chemformula');el.setRangeText('·',el.selectionStart,el.selectionEnd,'end');el.focus();cWire(el)},
 startcoeff:v=>{cDrafts[v]='';render(true)},
 revealeq:()=>{$('#eqwhy').hidden=!$('#eqwhy').hidden},
 nexteq:v=>{let list=questions.filter(q=>q.coeff);cEquation=list[(list.findIndex(t=>t.id===v)+1)%list.length].id;render(true)},
 chemBank:()=>{filter=freshFilter();filter.kind='配平';go('bank')}
};
function cExamChart(id){
 const table=(caption,rows)=>`<div class="tablewrap"><table><caption>${caption}</caption>${rows.map((row,k)=>'<tr>'+row.map((s,j)=>k===0||j===0?'<th>'+s+'</th>':'<td>'+s+'</td>').join('')+'</tr>').join('')}</table></div>`;
 if(id==='environment-4')return table('排水监测（模拟数据）',[['时期','水量 / m³','X 浓度 / (mg/L)'],['改造前',120,40],['改造后',180,20]]);
 if(id==='titer-4')return table('滴定管读数 · mL',[['组别','初读','终读'],['甲','0.12','20.12'],['乙','0.30','20.34'],['丙','1.05','21.07']]);
 if(id==='kinetics-4')return table('初始浓度与初速',[['组别','A (mol/L)','B (mol/L)','初速 mol/(L·s)'],['1','0.10','0.10','0.010'],['2','0.20','0.10','0.040'],['3','0.10','0.20','0.020']]);
 if(id==='control-4')return table('相同质量与酸用量，记录相同放气体积',[['组别','样品形态','温度','时间'],['甲','块状','25 ℃','86 s'],['乙','粉末','35 ℃','32 s']]);
 if(id==='titration-4')return `<svg class="qchart" role="img" aria-label="强酸强碱滴定曲线，加入20毫升标准液时pH为7" viewBox="0 0 475 243">${cTitrationGraph(20,0.1,0.1,20,40,true)}</svg>`;
 return ''
}

function chemSky(){
 return `<svg class="home-sky chemsky" viewBox="0 0 766 325" preserveAspectRatio="xMaxYMax meet" aria-hidden="true">
 <defs>
  <linearGradient id="chembench"><stop stop-color="#8f9fda" stop-opacity="0"/><stop offset=".13" stop-color="#8c9bda"/><stop offset="1" stop-color="#788cca"/></linearGradient>
  <linearGradient id="chemglass" x1="0" x2="1"><stop stop-color="#b5dcfc"/><stop offset=".25" stop-color="#fff"/><stop offset=".56" stop-color="#fbfaff"/><stop offset="1" stop-color="#adc9ed"/></linearGradient>
  <linearGradient id="cShade" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#d7d9fd"/><stop offset="1" stop-color="#bbc8f3"/></linearGradient>
 </defs>
 <g fill="none" stroke="#9b91d3" stroke-width="2.1" opacity=".7" stroke-linecap="round" stroke-linejoin="round">
 <path d="M54 204l24-14 25 14v28l-25 15-24-15Zm6 4v20m17 12 19-11m-17-32 17 10m7-3 18-11M54 232l-19 11M606 72l30-18 31 18v35l-31 17-30-17Z M612 78v24m25 15 21-13m-21-42 22 12m8-2 26-15m-26 50 26 15"/>
 <circle cx="637" cy="89" r="17"/><circle cx="699" cy="55" r="6"/><circle cx="698" cy="125" r="6"/>
 <path d="M279 53Q329 16 384 49" stroke-dasharray="4 8"/>
 </g>
 ${twinkle(84,125,7)}${twinkle(331,76,6)}${twinkle(577,127,6)}${twinkle(743,68,5)}${twinkle(99,262,5,'white')}
 <g transform="translate(37 35)rotate(-12 75 50)" fill="none" stroke-linecap="round">
 <path d="M11 42L46 12 91 37" stroke="${ink}" stroke-width="10"/><path d="M11 42L46 12 91 37" stroke="#b6a4ef" stroke-width="5"/>
 ${cBall(12,42,11,'white')+cBall(46,12,17,'#ff9767')+cBall(91,37,11,'white')}
 </g>
 <g stroke="${ink}" stroke-width="3.1" stroke-linejoin="round" stroke-linecap="round">
 <g transform="translate(126 84)scale(1.67)">
 <path d="M21 82Q2 83 1 113v9l7 1-2 22h80L72 91l-17-19Z" fill="#fcfeff"/>
 <path d="M12 123Q37 133 72 124l-4-44 9 12 12 53H8Z" stroke="none" fill="#c9ddfa"/>
 <path d="M70 91l13 6 16-11 11 11-17 21q-8 7-19 3Z" fill="#fcfeff"/>
 <path d="M74 114q11 4 17-1l14-14 4 2-16 18q-10 7-19 1Z" fill="#bcd1f9" stroke="none"/>
 <path d="M93 88l12-8 11 14-11 11Z" fill="#ff9750"/>
 <path d="M102 82l4-11q3-5 7 2l10-10q6-5 8 1l-8 14q10-3 9 5l-15 13Z" fill="#fff"/>
 <path d="M113 73l-1 6M117 82l6-4" stroke-width="1.5" fill="none"/>
 <path d="M2 117Q8 97 24 104l14 14-9 16L6 130Z" fill="white"/>
 <path d="M19 130l8-25 11 5-7 24Z" fill="#ff9850"/>
 <path d="M35 116q6-4 12 2l8 8-3 9-22-3Z" fill="#fff"/>
 <path d="M30 79l14 17 10-13 12-1-7 19-12 23-16-22-7-11Z" fill="#f2f8ff" stroke-width="2.1"/>
 <path d="M36 86l17 30 5-28" fill="#875fc4" stroke-width="2.1"/>
 <path d="M24 76Q38 86 71 81" fill="none" stroke-width="9"/>
 <path d="M26 76Q38 85 71 81" fill="none" stroke-width="4.6" stroke="#9fafe5"/>
 <path d="M62 105l8 2-1 10-11-1 1-10Z" fill="#d6e6fc" stroke-width="1.6"/>
 <path d="M63 101v8m5-8v9" stroke-width="1.7" stroke="${orange}"/>
 ${helmet(-4,-4,1.04,-6)}
 </g>
 <path d="M44 291H779V337H10Z" stroke="none" fill="url(#chembench)"/>
 <path d="M87 289H770" stroke="#6479a9" stroke-width="2.4"/>
 <path d="M114 304H766" stroke="#afc1ef" stroke-width="4"/>
 <ellipse cx="495" cy="288" rx="131" ry="7" fill="#7076b6" stroke="none" opacity=".6"/>
 <rect x="402" y="30" width="12" height="249" rx="5" fill="#879ace"/>
 <rect x="371" y="277" width="216" height="12" rx="5" fill="url(#cShade)"/>
 <path d="M406 62H484" stroke-width="9"/><path d="M406 62H484" stroke="#aabde5" stroke-width="4"/>
 <rect x="398" y="50" width="20" height="24" rx="4" fill="#ff9957"/><circle cx="408" cy="62" r="4.6" fill="#fff" stroke-width="2.5"/>
 <rect x="474" y="8" width="35" height="90" rx="5" fill="url(#chemglass)"/>
 <path d="M478 32q14 3 27 0v63h-27Z" fill="#91c6fa" stroke="none"/>
 ${seq(9,i=>line(475,18+i*8,475+(i%2?6:13),18+i*8,ink,1.55))}
 <path d="M497 17v63" stroke="white" stroke-width="3"/>
 <path d="M487 96v28l5 7 4-7V96" fill="#fff"/>
 <rect x="476" y="99" width="30" height="13" rx="5" fill="#ff9555"/>
 <path d="M500 106h24" stroke-width="5"/><rect x="519" y="97" width="9" height="17" rx="3" fill="#b3c8f3"/>
 <path id="chemDrop" d="M0-9C-18 13 18 13 0-9Z" fill="#67bddd" stroke-width="1.8" transform="translate(492 144)"/>
 <path d="M465 166V190L427 256Q418 276 440 277H543Q564 276 556 257L518 190V166Z" fill="url(#chemglass)" stroke-width="3.4"/>
 <path id="chemFluid" d="M448 223q22 6 43 0t44 0l18 36q7 14-12 14H441q-17 0-11-14Z" fill="#ffc249" stroke-width="1.9"/>
 <path d="M471 179v15l-30 57" fill="none" stroke="white" stroke-width="6.4"/>
 <path d="M532 230h-22m28 10h-13m20 11h-22m27 10h-14" stroke-width="1.9"/>
 <rect x="456" y="157" width="70" height="12" rx="5.7" fill="url(#chemglass)"/>
 <g transform="rotate(-5 676 192)"><rect x="582" y="153" width="143" height="66" rx="12" fill="#fdfaff" stroke-width="2.6"/>
 <rect x="591" y="162" width="125" height="47" rx="7" fill="#efeafd" stroke="none"/>
 <text x="603" y="193" fill="${ink}" stroke="none" font-size="21" font-weight="bold" font-family="Georgia">pH</text>
 <text id="coverPH" x="677" y="194" text-anchor="middle" stroke="none" fill="#6447aa" font-size="22" font-weight="700" font-family="Avenir Next, sans-serif">6.80</text></g>
 <path d="M606 248h101v26H606" fill="#e9defc"/><path d="M620 245v-14a7 7 0 0 1 14 0v42a7 7 0 0 1-14 0Z M660 230v41a7 7 0 0 1-14 0v-41m28 1v41a7 7 0 0 0 14 0v-41" fill="#fafcff" stroke-width="2.4"/>
 <path d="M627 254v18m26-25v25m28-12v12" stroke="#9264e3" stroke-width="8"/>
 <path d="M653 248v24" stroke="#f7b841" stroke-width="8"/><path d="M681 250v22" stroke="#40c4b3" stroke-width="8"/>
 <path d="M610 249v33m92-33v33" stroke-width="6.5"/>
 <rect x="601" y="243" width="110" height="8" rx="3" fill="#eab27b" stroke-width="2"/>
 <rect x="598" y="281" width="120" height="8" rx="3" fill="#efa664" stroke-width="2"/>
 </g></svg>`
}
function advanceChem(t){
 let droplet=$('#chemDrop'),liquid=$('#chemFluid'),label=$('#coverPH');if(!droplet||!liquid||!label)return;
 const f=(t%1100)/1100,p=1.6+10.8*((t%9300)/9300),fill=cBTB(p);
 droplet.setAttribute('transform',`translate(492 ${137+39*f*f})`);droplet.style.opacity=String(cClamp((.95-f)*6));
 liquid.setAttribute('fill',fill);label.textContent=p.toFixed(1);
 let w=cs(t/270)*3;liquid.setAttribute('d',`M448 223q22 ${w} 43 0t44 0l18 36q7 14-12 14H441q-17 0-11-14Z`)
}
function chemSpot(i){
 const drawings=[
 `<path d="M61 19v60M26 85h76M23 29l82-8M31 30 11 68h39L31 30M93 23 73 60h39Z" stroke="${ink}" fill="none"/><path d="M11 68q19 23 39 0Z" fill="#62a9f9"/><path d="M73 60q19 23 39 0Z" fill="#ffb346"/><circle cx="61" cy="25" r="7" fill="white"/><circle cx="31" cy="60" r="8" fill="#96d3f5"/>${twinkle(109,10,5)}`,
 `<g transform="rotate(-9 57 52)"><rect x="17" y="16" width="55" height="66" rx="9" fill="#fff5e7"/><text x="26" y="36" font-size="12" fill="${ink}" stroke="none">11</text><text x="25" y="64" fill="${ink}" font-size="28" font-weight="700" stroke="none">Na</text></g><g transform="rotate(12 89 64)"><rect x="64" y="29" width="49" height="58" rx="9" fill="#ff9d77"/><text x="73" y="47" font-size="11" fill="${ink}" stroke="none">17</text><text x="76" y="73" font-size="26" fill="${ink}" stroke="none" font-weight="700">Cl</text></g>${twinkle(84,13,4)}`,
 `<rect x="19" y="51" width="88" height="37" rx="5" fill="#90dcca"/><path d="M28 53V30h22m29 0h18v24" fill="none"/><rect x="23" y="35" width="15" height="41" fill="#76a5dc"/><rect x="84" y="35" width="15" height="41" fill="#ff9064"/><path d="M66 10 46 34h13l-4 19 23-28H64Z" fill="#ffdc5a"/><path d="M46 65h10m13 9h10m-5-5v10"/>${twinkle(106,21,4)}`,
 `<path d="M30 24 58 53l42-22M58 53l27 30M58 53 21 75" stroke-width="9"/><path d="M30 24 58 53l42-22M58 53l27 30M58 53 21 75" stroke="#9dafce" stroke-width="4"/>${[[30,24],[100,31],[85,83],[21,75]].map(([x,y])=>cBall(x,y,11,'#fff')).join('')+cBall(58,53,18,'#ffbc46')+twinkle(65,12,5)}`,
 `<path d="M44 24l31 16v34L44 91 14 74V40Z" fill="#d2bdf9"/><circle cx="44" cy="57" r="21" fill="none"/><path d="M75 40l20-14m-20 48 26 13" stroke-width="4"/><circle cx="100" cy="21" r="12" fill="#ff895d"/><circle cx="105" cy="88" r="8" fill="white"/>${twinkle(106,56,5)}`,
 `<g transform="rotate(27 61 54)"><path d="M39 14h24v59a12 12 0 0 1-24 0Z" fill="#fff"/><path d="M39 47h24v26a12 12 0 0 1-24 0Z" fill="#61ddb2"/><rect x="34" y="9" width="34" height="9" rx="4" fill="#c6f0ec"/><path d="M46 24v43" stroke="white" stroke-width="3"/></g><circle cx="83" cy="46" r="7" fill="#fcd16e"/><circle cx="99" cy="20" r="5" fill="#b9deff"/>${twinkle(44,23,5)+twinkle(90,81,5)}`
 ];
 return `<svg class="spot" viewBox="0 0 126 102" fill="none" stroke="${ink}" stroke-linejoin="round" stroke-linecap="round" stroke-width="2.5" aria-hidden="true">${drawings[i]}</svg>`
}

// 学科注册表。旧物理地址与本地档案的名称保持不变。
const subjects={
 math:{
 icon:'Sigma',name:'数学',display:'高中数学',path:'math/',key:'math-roam-bj-v1',appId:'数学漫游·个人学习档案',content:courses.math,models:mathLabs,
 areas:['集合与代数','函数与导数','三角与向量','立体几何','解析几何','概率与统计'],colors:[4,0,3,5,2,1],
 areasIntro:['集合、逻辑、复数、数列与不等式','从函数变化到导数证明','单位圆、向量与解三角形','从直观图到空间向量','用方程研究直线和圆锥曲线','用数据描述与预测随机现象'],
 bookIntro:['集合、函数与三角','向量、复数、立体几何与概率统计','空间向量与解析几何','数列与导数','计数、分布与统计','数学建模、推理与创新'],
 chapterLabel:t=>t.b<2?t.ch:t.b<5?t.ch-10:t.ch-18,core:5,scope:'五册',first:'sets',feature:'ellipse',demo:'ellipse',eye:'选择性必修一',chapter:'圆锥曲线',
 question:'一根绳、两枚图钉，为什么能画出椭圆？',featureName:'椭圆的定义',art:mathSky,spot:mathSpot,illustration:advanceMath,
 picks:['unit','tangent','cube'],keywords:['集合','函数','三角','向量','椭圆','数列','导数','概率'],guidedName:'建模与探究',guided:t=>t.b===5,
 diagnostic:['quadineq-1','logfun-2','dotproduct-2','variance-2','circle-2','ellipse-2','ap-2','chain-2','comb-2','conditional-2'],
 methods:'必修一先打好代数与函数基础，再学必修二。选择性必修三册覆盖空间向量、解析几何、数列、导数、计数与概率统计。做北京情境题时，先画图、写约束，再演算并用边界或反例检验。',scopeNote:'主线按人教 A 版高中数学必修两册和选择性必修三册组织，参考《普通高中数学课程标准（2017 年版 2025 年修订）》及 2025 年北京卷公开评析。数学建模与探究单列为拓展，包括新定义、反例、归纳和构造。',
 experiment:'数学演示',labName:'数学探索室',guideIntro:'用生活中的问题建立模型，在证明中写清必要条件与充分性。试着从小规模例子出发，找一个反例或给出一般证明。'
 },
 physics:{
 icon:'Atom',name:'物理',display:'高中物理',path:'',key:'physics-roam-bj-v1',appId:'物理漫游·个人学习档案',content:courses.physics,models:physicsLabs,
 areas:['力学','电磁学','波与光','热学','近代物理','实验探究'],colors:[0,3,1,2,5,4,0],
 areasIntro:['从运动轨迹到宇宙航行','从静电场到电磁感应','观察振动、传播与成像','理解分子运动与能量','探索量子、原子与宇宙','练习操作、测量与数据分析'],
 bookIntro:['运动与相互作用','曲线运动与能量','静电场与电路','动量、波与光','磁场与电磁感应','热学与近代物理','生活、科技与前沿'],
 chapterLabel:t=>t.b<3?t.ch:chapter(t).order,core:6,scope:'六册',first:'model',feature:'flat',demo:'throw',eye:'必修二',chapter:'抛体运动',question:'小球水平飞出，初速度会影响它落地的时间吗？',featureName:'平抛运动',art:homeSky,spot,illustration:advancePhysics,
 picks:['orbit','wave','light'],keywords:['牛顿','平抛','电磁感应','单摆','光电效应','动量','误差'],guidedName:'实验指导',guided:t=>t.area===5,
 diagnostic:['graph-2','newton-3','flat-1','energy-2','equip-2','battery-2','conserve-2','wavegraph-2','lorentz-1','faraday-2','first-2','photo-2'],
 methods:'基础阶段按必修一至三推进，逐项练实验。准备北京等级性考试时，补齐选择性必修三册，再按力学、电磁学等模块做综合题。遇到错误时写下漏掉的条件，隔天在错题本回测。',scopeNote:'课程按常见人教版六册的主线整理，参考《普通高中物理课程标准（2017 年版 2025 年修订）》与北京教育考试院《2024 年北京市学业水平等级性考试物理试卷评析》提到的建模、实验探究和证据推理。选修拓展为主题导读。',
 experiment:'实验室',labName:'互动实验室',guideIntro:'先明确实验目的和变量，再记录读数、处理数据、分析误差。实际操作请在教师指导下按学校实验规范完成。'
 },
 chem:{
 icon:'FlaskConical',name:'化学',display:'高中化学',path:'chem/',key:'chem-roam-bj-v1',appId:'化学漫游·个人学习档案',content:courses.chem,models:chemLabs,
 areas:['基础与计量','元素化合物','反应原理','结构与性质','有机化学','实验探究'],colors:[0,1,2,3,4,5],
 areasIntro:['分类、电离、守恒与物质的量','典型元素的价态、转化与应用','热力学、速率、平衡与电化学','电子排布、分子构型与晶体','官能团、结构推断与合成材料','操作、证据、数据与工业流程'],
 bookIntro:['物质变化、计量、元素与周期律','非金属、反应能量与有机入门','化学反应原理','物质结构与性质','有机化学基础','实验操作与综合推理'],
 core:5,scope:'五册',first:'classify',chapterLabel:t=>t.b<2?t.ch:chapter(t).order,feature:'titration',demo:'titrate',eye:'选择性必修一',chapter:'水溶液中的平衡',question:'为什么只多加一滴，溶液颜色就变了？',featureName:'酸碱滴定',
 art:chemSky,spot:chemSpot,illustration:advanceChem,picks:['molecule','equilibrium','cell'],keywords:['物质的量','氧化还原','化学平衡','pH','官能团','晶胞','滴定'],
 guidedName:'实验指导',guided:t=>t.area===5,
 diagnostic:['classify-1','mole-2','heat-1','ethanol-2','ph-2','constant-2','shape-1','crystal-2','functional-1','isomer-2'],
 methods:'先学两册必修，再按反应原理、物质结构和有机化学三册推进。遇到综合题，先找变化前后的物质和守恒量，再用实验现象或数据验证。计量题以题给数据为准，填化学式时可用普通数字。配平题的系数 1 也要填写。',
 scopeNote:'按人教版高中化学必修两册和选择性必修三册组织，另设实验与综合。参考《普通高中化学课程标准（2017 年版 2025 年修订）》和《北京考试报》2025 年北京高考化学卷试题评析，练习强调结构与性质、证据推理及真实情境。周期表参照中国化学会公开的中文元素表，计算使用教学近似值。',
 experiment:'化学实验',labName:'化学实验室',guideIntro:'先看安全要求和研究变量，再核对读数、证据与误差。模型中的粒子大小、运动与时间可按教学需要简化。真实实验须遵循学校规范并由教师指导。'
 }
};
const courseIds=Object.keys(subjects),courseCache=new Map();
const schoolId='学科漫游·多科学习档案';
let subject='',spec,titles,topics,chapters,questions,T,Q,areaNames,areaDescriptions,bookColors,bookDesc,entryTest,key,appId,schoolImport=null;
// 四个入口共享资源。学科由目录决定，页内课程、题库等仍使用锚点。
const learnRoot=new URL('.',document.currentScript.src);
const folders={campus:'',physics:'physics/',math:'math/',chem:'chemistry/'};
const landing={campus:'campus',physics:'think',math:'home',chem:'home'};
const learnPaths=Object.fromEntries(Object.entries(folders).map(([id,dir])=>[id,new URL(dir||'.',learnRoot).pathname]));
function learnRoute(){
 const path=location.pathname.replace(/index\.html$/,'');
 let id=Object.keys(learnPaths).find(k=>learnPaths[k]===path);
 let view=location.hash.slice(1);
 // 兼容旧版分享的 /learn/#math/home、#chem/home 和 #think 等链接。
 if(view==='campus')id='campus';
 else if(id==='campus'&&view){
  id=courseIds.find(k=>subjects[k].path&&view.startsWith(subjects[k].path))||'physics';
  view=view.slice(subjects[id].path.length);
 }
 return {id,view:view||landing[id]};
}
function requestedCourse(){
 const {id}=learnRoute();
 return id==='campus'?'math':id;
}
function activate(id){
 if(id===subject)return;
 if(subject)courseCache.set(subject,{state,storeError,storageBlocked});
 subject=id;spec=subjects[id];({titles,topics,chapters,questions}=spec.content);labs=spec.models;areaNames=spec.areas;bookColors=spec.colors;
 areaDescriptions=spec.areasIntro;bookDesc=spec.bookIntro;entryTest=spec.diagnostic;key=spec.key;appId=spec.appId;
 T=spec.byTopic??=Object.fromEntries(topics.map(t=>[t.id,t]));
 Q=spec.byQuestion??=Object.fromEntries(questions.map(q=>[q.id,q]));
 const cached=courseCache.get(id);
 if(cached){({state,storeError,storageBlocked}=cached);return}
 state=initial();storeError='';storageBlocked=false;
 try{
  const raw=localStorage.getItem(key);
  if(raw)state=validate(JSON.parse(raw))
 }catch(e){storeError='浏览器无法读取'+spec.name+'学习档案，已暂停写入。请导出本次学习记录或导入有效备份。';storageBlocked=true}
}
function within(id,fn){let before=subject;activate(id);try{return fn()}finally{activate(before)}}
function resetSubjectView(){
 filter=freshFilter();journalTerm='';notef='open';errorsf='wrong';chosenSample='';mapQuery='';mapState='';expanded.clear();lastMap='';lastView='';incoming=null;
}
function hrefFor(to,id=subject){
 if(to==='campus')id='campus';
 return learnPaths[id]+(location.protocol==='file:'?'index.html':'')+(to===landing[id]?'':'#'+to);
}
function navigate(dest){
 closeDialog();
 if(location.protocol==='file:' && dest.split('#')[0]!==location.pathname){
  location.assign(new URL('file://'+dest));return
 }
 if(location.pathname+location.hash!==dest)history.pushState(null,'',dest);
 render();
}
function jumpLink(id,to,html,cls=''){return `<a class="${cls}" href="${esc(hrefFor(to,id))}">${html}</a>`}
function wordmark(){
 return `<a class="brand" href="${hrefFor('campus')}" title="回到学科总览">${brand}<span>学科漫游</span></a>`
}
function chooseSubject(){
 showDialog('切换学科',`<p class="muted smalltext">每科独立保存课程进度、错题与手记。</p>${courseIds.map(id=>within(id,()=>jumpLink(id,landing[id],icons(subjects[id].icon,24)+`<span><strong>${spec.display}</strong><small>已学 ${stats().num} / ${topics.length} 课 · ${stats().wrong} 道待订正</small></span>`+icons('ChevronRight',17),'draftrow'))).join('')}${link('campus',icons('LayoutGrid',16)+' 查看学科总览','textbtn')}`)
}
function advancePhysics(time){
 let ball=$('#flyball'),s=$('#ball-shadow');if(!ball)return;
 let t=time%3700,u=Math.min(1,t/2770),x=306+386*u,y=87+171*u*u;
 ball.setAttribute('transform',`translate(${x} ${y}) rotate(${u*335})`);
 ball.style.opacity=String(t>3310?(3700-t)/390:Math.min(1,t/180));
 if(s)s.style.opacity=String(u*u*.45)
}
function animateCovers(ids){
 let btn=$('[data-act="fly"]'),id,playing=!state.noMotion,elapsed=1320,last=0;
 const draw=()=>ids.forEach(k=>subjects[k].illustration(elapsed));
 const tick=t=>{if(!playing)return;if(last)elapsed+=Math.min(t-last,70);last=t;draw();id=requestAnimationFrame(tick)};
 const refresh=()=>{if(!btn)return;btn.innerHTML=icons(playing?'Pause':'Play',15);btn.title=playing?'暂停动画':'播放动画';btn.setAttribute('aria-label',btn.title)};
 draw();refresh();if(playing)id=requestAnimationFrame(tick);
 homeMotion=()=>{playing=!playing;cancelAnimationFrame(id);last=0;if(playing)id=requestAnimationFrame(tick);refresh()};
 stopped=()=>{playing=false;cancelAnimationFrame(id)}
}
function campusCover(id){
 return within(id,()=>{
  const st=stats(),prev=T[state.last],active=state.session&&!state.session.finished,action=active?'quiz':prev?'lesson/'+prev.id:'home';
  return `<article class="panel schoolcard sc-${id}">
  ${jumpLink(id,landing[id],`<div class="scenery">${spec.art()}<div class="posterlabel">${icons(subjects[id].icon,19)}${spec.display}</div></div>`,'poster')}
  <div class="cardbody">
   <div class="schoolstats">${[[topics.length,'节课程'],[questions.length,'道练习'],[Object.keys(labs).length,'个演示']].map(([v,l])=>`<div><strong>${v}</strong><span>${l}</span></div>`).join('')}</div>
   <div class="schoolmeter">${bar(st.num,topics.length)}<span>已学 ${st.num} / ${topics.length} 课</span></div>
   <div class="schoolactions">${jumpLink(id,landing[id],'进入'+spec.name+icons('ArrowRight',18),'btn '+(id==='math'?'primary':'dark'))}
   ${active||prev?jumpLink(id,action,icons('CirclePlay',17)+(active?'继续答题':'继续学习'),'btn secondary'):jumpLink(id,'map/book/0',icons('BookOpen',17)+' 从必修一开始','btn secondary')}</div>
  </div></article>`
 })
}
function campus(){
 let info=courseIds.map(id=>within(id,()=>({id,st:stats(),seen:todayWork().q.length,due:reviewSet().length,notes:issues().length,latest:T[state.last],samples:state.samples.length})));
 let tot=f=>info.reduce((v,r)=>v+f(r),0),history=info.filter(v=>v.st.n||v.latest||v.samples||v.notes);
 let now=new Date(),label=now.getFullYear()+' 年 '+(now.getMonth()+1)+' 月 '+now.getDate()+' 日　星期'+'日一二三四五六'[now.getDay()];
 return `<div class="wrap page campus"><section class="campustitle"><div><h1>我的自习室<svg width="35" height="32" viewBox="0 0 35 32" aria-hidden="true">${twinkle(14,12,9,'#f97b3b')}${twinkle(27,24,5,'#ffa931')}</svg></h1><p>北京高中 · ${label}</p></div>
 <div class="campus-tools">${icoBtn('fly','Pause','暂停动画','','',15)}${act('schoolGuide',icons('Compass',17)+' 学习指南','btn secondary small')}</div></section>
 <section class="schoolgrid">${courseIds.map(campusCover).join('')}</section>
 <section class="campusactivity"><div class="sectiontitle"><h2>学习概览</h2><span class="subtle">${icons('Laptop',15)} 仅保存在本机</span></div>
 <div class="panel combined">${[['PenLine','今日已练',tot(r=>r.seen),'题'],['BadgeCheck','三档过关',tot(r=>r.st.passedN),'课'],['History','待复习',tot(r=>r.due),'题'],['CircleHelp','待解决疑问',tot(r=>r.notes),'条']].map(([i,n,v,unit],index)=>act('campusIndex',`<div class="overview-icon">${icons(i,23)}</div><span><small>${n}</small><b>${v}</b> ${unit}</span>${icons('ChevronRight',16)}`,'counter',index)).join('')}</div></section>
 <section class="quicktrails">${history.length?`<h2>最近学习</h2>${history.map(r=>jumpLink(r.id,r.latest?'lesson/'+r.latest.id:'journal/progress',`<span>${subjects[r.id].name}</span><b>${r.latest?.name||'查看学习进度'}</b><small>已答 ${r.st.qs} 题</small>${icons('ChevronRight',17)}`,'panel pastrow')).join('')}`:`<h2>从一个问题开始</h2><div class="teasers">${[['math','ellipse','两枚图钉能画出怎样的椭圆？'],['physics','throw','先落地的是哪一颗球？'],['chem','titrate','一滴溶液能改变什么？']].map(([id,lab,name])=>jumpLink(id,'lab/'+lab,icons('CirclePlay',21)+`<div><small>${subjects[id].name} · 互动演示</small><h3>${name}</h3></div>`+icons('ArrowUpRight',18),'panel smallteaser')).join('')}</div>`}</section></div>`
}
function campusNav(){
 $('#top').innerHTML=`<div class="wrap bar schoolbar">${wordmark()}<div class="tools">${act('schoolSearch',icons('Search',18)+'<span>跨学科搜索</span><kbd>/</kbd>','searchtrigger','','aria-label="搜索各科课程与题目"')}<div class="divider"></div>${act('schoolSettings',icons('Database',16)+' <span>学习档案</span>','btn small secondary archivebtn')}${act('schoolSettings',smallAvatar(),'avatar','','aria-label="学习档案与备份"')}</div></div>`;
 $('#foot').innerHTML=`<div class="wrap footerbar"><span>${icons('Laptop',16)} 学科漫游 · 本机保存 </span><div>${act('schoolGuide','学习指南','textbtn')}${act('schoolSettings','数据备份','textbtn')}</div></div>`
}
function schoolGuide(){
 showDialog('怎样使用学科漫游',`<div class="reader"><h3>按科目选择起点</h3><p>在首页选择学科，再到“知识地图”做起点自测。数学按人教 A 版五册主线另加建模与探究，物理以六册主线和选修拓展组织。化学按五册主线另设实验与综合，首页提供元素周期表、摩尔质量和配平工具。各科练习均为原创，北京情境题用于训练综合分析，不代表官方试卷。</p>
 <h3>从理解到独立解题</h3><p>先遮住例题过程，试着画图或列出假设。调节演示参数，核对预测并保存数据。完成三档练习，再做章节自测。开放题按要点自评，答错的题会进入错题本。</p>
 <h3>物理 · 想通一题</h3><p>选一道学校作业或一个内置情境，不用两套都做。卡住再看一句提示，能继续就停。隔三天，换个情境试试自己能不能想到那一步。</p>
 <h3>保存与复习</h3><p>点“学科漫游”或陪练页右上角的“学科总览”回到这里。各科进度分别保存在当前浏览器中。清理浏览数据或换设备前，请从“学习档案”导出总备份。</p>
 <div class="group">${courseIds.map(id=>jumpLink(id,'map',subjects[id].display+icons('ArrowRight',15),'btn dark small')).join('')}</div></div>`)
}
function campusIndex(index){
 let i=Number(index),title=['今日已练','三档过关','待复习','待解决疑问'][i];
 showDialog(title,courseIds.map(id=>within(id,()=>{
  let count=[todayWork().q.length,stats().passedN,reviewSet().length,issues().length][i];
  let to=['journal/history','journal/progress','journal/errors','journal/notes'][i];
  return act('campusJump',`${icons(subjects[id].icon,22)}<span><strong>${spec.display}</strong><small>${title} ${count} ${['题','课','题','条'][i]}</small></span>${icons('ChevronRight',17)}`,'draftrow',id+':'+to+':'+i)
 })).join(''))
}
function schoolSearch(){
 showDialog('跨学科搜索',`<label class="searchbox largebox">${icons('Search',21)}<input id="schoolterm" type="search" placeholder="试试 向量、速度、化学平衡" autofocus autocomplete="off" aria-label="搜索所有学科"></label><div id="schoolhits">${schoolHits('')}</div>`,'finder')
}
function schoolHits(v){
 let term=v.trim();
 if(!term)return `<h3 class="smalltitle">常用入口</h3><div class="related-list">${courseIds.map(id=>jumpLink(id,'map',icons('Map',16)+subjects[id].name+'知识地图','chip')+jumpLink(id,'bank',icons('NotebookPen',16)+subjects[id].name+'题库','chip')).join('')}</div>`;
 return courseIds.map(id=>within(id,()=>{
 let hits=topics.filter(t=>match(topicStr(t),term)).sort((a,b)=>Number(match(b.name,term))-Number(match(a.name,term))),sims=Object.values(labs).filter(l=>match(l.name+l.prompt,term)),qs=questions.filter(q=>match(q.stem+(q.context||''),term));
 if(!(hits.length+sims.length+qs.length))return '';
 return `<h3 class="smalltitle">${spec.name} · ${hits.length} 节课 · ${sims.length} 个演示 · ${qs.length} 道题</h3>`+
 hits.slice(0,6).map(t=>link('lesson/'+t.id,icons('BookOpen',17)+esc(t.name)+'<small>'+titles[t.b]+'</small>','findline')).join('')+
 sims.slice(0,4).map(l=>link('lab/'+l.id,icons('CirclePlay',17)+l.name,'findline')).join('')+
 qs.slice(0,3).map(q=>act('schoolOne',levelChip(q)+esc(q.stem),'findline',id+':'+q.id)).join('')
 })).join('')||blank('Search','没有找到匹配内容','试着输入一个短一些的概念或符号。')
}
function schoolSettings(){
 showDialog('学习档案',`<div class="profilebar">${smallAvatar()}<div><h3>本机学习档案</h3><span class="muted">各科单独记分，也能一起备份</span></div></div>
 ${courseIds.map(id=>within(id,()=>`<div class="prefrow"><div><strong>${spec.display}</strong><p class="smalltext muted">${stats().num} 节已学完 · ${stats().qs} 道已答题 · ${state.notes.length} 条手记</p></div>${jumpLink(id,'journal/progress','查看进度 '+icons('ChevronRight',15),'textbtn')}</div>`)).join('')}
 <label class="prefrow"><strong>自动播放演示</strong><input role="switch" type="checkbox" id="schoolmotion" ${!state.noMotion?'checked':''}></label>
 <h3 class="preftitle">备份与迁移</h3><p>记录只保存在当前浏览器，不会自动跨设备同步。使用隐私模式或清理浏览数据可能丢失记录。从离线版迁移时，请先在原版导出，再到这里导入备份。</p>
 <div class="group backupactions">${act('allBackup',icons('Download',16)+' 导出全部','btn dark small')}${act('restore',icons('Upload',16)+' 导入备份','btn secondary small')}</div><p class="muted smalltext">支持全科备份、原有双科备份及单科档案。导入前会列出要合并的科目。</p>`)
}
function downloadArchive(payload,name){
 const blob=new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');
 a.href=url;a.download=name+'_'+today()+'.json';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),8000);toast('已发起下载，请保管好备份文件')
}
function schoolBackup(){
 const data=Object.fromEntries(courseIds.map(id=>[id,within(id,()=>state)]));
 downloadArchive({app:schoolId,version:1,exportedAt:new Date().toISOString(),data},'学科漫游全部学习备份')
}
async function uploadSchool(file){
 if(!file)return;
 try{
  if(file.size>48e6)throw Error();
  const d=JSON.parse(await file.text());
  if(d.version!==1||!record(d.data))throw Error();
  let inputs=d.data;
  if(d.app!==schoolId){const id=courseIds.find(k=>subjects[k].appId===d.app);if(!id)throw Error();inputs={[id]:d.data}}
  const keys=Object.keys(inputs);if(!keys.length||keys.some(id=>!courseIds.includes(id)))throw Error();
  const checked=keys.map(id=>[id,within(id,()=>validate(inputs[id]))]);
  schoolImport=checked;
  showDialog('确认合并学习档案',checked.map(([id,d])=>`<div class="prefrow"><b>${subjects[id].name}</b><span>${Object.keys(d.study).length} 节课 · ${Object.keys(d.answers).length} 道题 · ${d.notes.length} 条手记</span></div>`).join('')+
   `<p>已完成的课程和收藏会合并。相同习题及手记采用较新的记录，每日目标与播放偏好以备份为准。未列出的科目保持原样。</p><div class="formrow">${act('close','取消','btn secondary small')}${act('schoolMerge','确认合并','btn primary small')}</div>`)
 }catch{schoolImport=null;showDialog('无法导入',`<p>没有更改学习记录。请使用学科漫游或旧版物理漫游导出的完整 JSON 文件。</p>${act('schoolSettings','返回学习档案','btn secondary small')}`)}
}
function mergeSchool(){
 if(!schoolImport)return;
 const failed=[];
 for(const [id,d] of schoolImport)within(id,()=>{incoming=d;mergeRecords(true);if(storeError)failed.push(spec.name)});
 schoolImport=null;closeDialog();render(true);toast(failed.length?failed.join('、')+'暂时无法持久保存，请导出备份':'已合并学习档案')
}
let requestedItem=null;
function visitSubject(id,sub,extra){
 requestedItem=extra;navigate(hrefFor(sub,id))
}
function renderCampus(){
 campusNav();let main=$('#main');main.innerHTML=campus();main.focus({preventScroll:true});document.title='学科漫游 · 北京高中自习室';
 document.documentElement.dataset.page='campus';document.documentElement.dataset.subject='campus';
 const fails=courseIds.filter(id=>within(id,()=>!!storeError)).map(id=>subjects[id].name);
 $('#storewarning').hidden=!fails.length;$('#storewarning').innerHTML=fails.length?'浏览器无法保存或读取'+fails.join('、')+'档案，请先备份。 '+act('schoolSettings','学习档案','textbtn'):'';
 lastView='campus';animateCovers(courseIds);window.scrollTo(0,0)
}
const subjectActions={
 subjects:chooseSubject,schoolGuide,schoolSettings,schoolSearch,allBackup:schoolBackup,schoolMerge:mergeSchool,campusIndex,
 schoolOne:v=>{let [id,q]=v.split(':');visitSubject(id,'bank',{q})},
 campusJump:v=>{let [id,page,tab]=v.split(':');visitSubject(id,page,{tab})}
};
// 跨学科关系使用各学科内的课程编号，不合并作答记录。
const connections=[
 ['chem','ph','math','logfun','pH 变化一格，氢离子浓度变了多少？','稀溶液中 pH=−lg[H⁺]。由 pH 3 增至 5，氢离子浓度从 10⁻³ 降至 10⁻⁵ mol/L，缩小为原来的百分之一。'],
 ['chem','extract','math','sequence','为什么分次萃取常更有效？','若每次使用等量新萃取剂，都使水相中目标物只剩原量的60%，连续 n 次后留下的是初始量的 0.6ⁿ。这是由固定倍数定义的递推关系。'],
 ['chem','kinetics','math','mono','反应速率与图像斜率','在同一体积下，反应物浓度由 0.8 mol/L 降到 0.2 mol/L 用了30 s。浓度图割线斜率为 −0.02，平均消耗速率为其绝对值 0.02 mol/(L·s)。'],
 ['chem','density','math','volume','晶胞的棱长与体积','立方晶胞棱长为 0.5 nm，即 5×10⁻⁸ cm。体积为棱长的三次方，等于 1.25×10⁻²² cm³。长度单位的换算因子也需要立方。'],
 ['chem','polar','math','vecangle','分子的极性与向量合成','两个等大的键偶极夹角为 θ，合向量长度平方为 2a²(1+cosθ)。夹角180°时正好抵消，夹角变小则不再抵消。'],
 ['chem','faraday','physics','current','电流、时间与电子的量','电镀时通过电路的总电荷量 Q=It。以法拉第常数 96500 C/mol 计算，1930 C 对应 0.020 mol 电子，若全部用于还原铜离子，可得 0.010 mol 铜。'],
 ['chem','calorimeter','physics','first','反应放热与量热器吸热','忽略向环境散热时，反应体系放出的热由溶液和容器吸收。量到溶液温度上升，说明溶液吸热。用反应作为研究对象时，热量要取负值。'],
 ['chem','spectra','physics','bohr','焰色和特征光谱','激发态原子发光时光子能量由能级差决定。波长越短，单个光子的能量越高。不同元素能级结构不同，因此特征谱线能帮助识别元素。'],
 ['chem','atom','physics','nucleus','同位素也可能有不同中子数','Cl 的核电荷数为17，质量数35和37的两种原子分别含18和20个中子。电离只改变核外电子数，不改变元素种类。'],
 ['chem','gas','physics','temp','同温同压时体积为什么能反映分子数？','由理想气体关系 V=nRT/p 可见，在温度和压强相同的条件下，体积与物质的量成正比。固定压强时还须用热力学温度判断体积变化。'],
 ['math','deriv','physics','speed','瞬时速度为什么是切线斜率？','把函数的输入换成时间 t，输出换成位置 x。对 x(t)=t²，从 t=2 到 2+h 的平均速度为 4+h。间隔趋于零时速度趋向 4 m/s，注意位置和时间要分别以米、秒计。'],
 ['math','parabola','physics','flat','抛物线的开口能告诉你初速度吗？','向下为正，消去平抛式中的 t 得 y=gx²/(2v₀²)。同一坐标比例、同一重力场中，初速度越大，二次项系数越小。两倍初速对应四分之一的系数。'],
 ['math','ellipse','physics','kepler','太阳应该画在椭圆的哪里？','在理想二体近似下，以太阳为参考，行星轨道的一个焦点是太阳。若 a=5、c=3，近日点与远日点到太阳的距离分别为2和8，二者之和是长轴长。'],
 ['math','vector','physics','vector','两个力怎样相加？','向东 3 N 与向北 4 N 的力可用坐标 (3,0)、(0,4) 表示。相加得 (3,4)，合力大小是 5 N。试把两个力的夹角改为 60°，再比较合力。'],
 ['math','dotproduct','physics','work','为什么斜着拉箱子要乘余弦？','恒力的功是力与位移的数量积。20 N 的力与位移夹角60°，移动3 m 时做功 20×3×cos60°=30 J。夹角变成120°时，数量积和功都变为负。'],
 ['math','unitcircle','physics','circle','匀速圆周运动的坐标怎样写？','取圆心为原点，半径 r，起点在 x 轴正半轴，逆时针以角速度 ω 转动，则 x=r cos(ωt)，y=r sin(ωt)。一圈所用时间为 2π/ω。'],
 ['math','wave','physics','harmonic','简谐运动图像中的振幅和周期在哪里？','对位移 x=0.1sin(4πt)，最大偏离为 0.1 m，转过 2π 的相位需 0.5 s。把正弦系数加倍只改变振幅，频率仍为 2 Hz。'],
 ['math','gp','physics','decay','经历相等的时间，母核数怎样变化？','用期望值描述大量母核。每过一个半衰期，未衰变的母核期望数乘 1/2。初值 800，连续三次得到400、200、100。实际计数会因随机性有波动。'],
 ['math','regression','physics','battery','实验图上的斜率和截距有什么单位？','把电流 I 记作 x，端电压 U 记作 y。若直线拟合为 U=1.5−0.5I，则纵截距给出电动势 1.5 V，斜率为 −0.5 V/A，对应内阻 0.5 Ω。'],
 ['math','powers','physics','gas','等温压缩为什么画出一支双曲线？','一定量理想气体等温时，pV=C，故 p=C/V。体积从 3 L 压到 2 L，压强变成原来的 1.5 倍。物理条件只允许 V＞0。'],
 ['math','line','physics','graph','速度图像的斜率为什么是加速度？','把横坐标改为时间，纵坐标改为速度。速度从 3 m/s 在 4 s 内匀增至 11 m/s，斜率为 (11−3)/4=2 m/s²。在位置图上，同样的斜率运算得到的却是速度。'],
 ['math','radian','physics','turn','同一段弧长在不同半径的弯道上转过多少角？','弧长 s=rθ。走过相同的 10 m 弧长，在半径 20 m 的弯道转过 0.5 弧度，在半径 40 m 的弯道只转过 0.25 弧度。']
];
function acrossLesson(t){
 const row=connections.find(r=>(r[0]===subject&&r[1]===t.id)||(r[2]===subject&&r[3]===t.id));
 if(!row)return '';
 const [to,id]=row[0]===subject?[row[2],row[3]]:[row[0],row[1]],s=subjects[to],peer=s.content.topics.find(a=>a.id===id);
 if(!peer)return '';
 return `<section class="panel lesson-bridge"><div class="bridge-tag">${icons('Orbit',16)} 跨学科思考　${spec.name} → ${s.name}</div><h3>${row[4]}</h3><p>${row[5]}</p><div class="group">${jumpLink(to,'lesson/'+id,peer.name+icons('ArrowUpRight',15),'textbtn cross-topic')}${jumpLink(to,'lab/'+peer.lab,icons('CirclePlay',16)+s.name+'演示','textbtn cross-lab')}</div></section>`
}

const coachScenes=(()=>{
 const ink='#153f44',gold='#ffb637',red='#fa6b38';
 const lines=`stroke="${ink}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"`;
 const txt=(x,y,s,size=17,fill=ink)=>`<text x="${x}" y="${y}" fill="${fill}" text-anchor="middle" font-size="${size}" font-weight="700">${s}</text>`;
 function landscape(){
  return `<defs>
   <linearGradient id="ctSky" x2="0" y2="1"><stop stop-color="#a7dbdf"/><stop offset=".7" stop-color="#f4f1cf"/></linearGradient>
   <pattern id="ctGlass" width="13" height="18" patternUnits="userSpaceOnUse"><rect x="3" y="2" width="6" height="11" rx="1" fill="#e6f7dc" opacity=".5"/></pattern>
   <pattern id="ctDots" width="5" height="5" patternUnits="userSpaceOnUse"><circle cx="1" cy="2" r=".8" fill="${ink}" opacity=".18"/></pattern>
   <path id="ctCloud" d="M0 0Q2-13 28-12C35-43 80-45 86-18Q113-27 124-7Q148-6 149 0Z" fill="#fffef1"/>
   </defs>
   <path fill="url(#ctSky)" d="M-160-300H720V720H-160Z"/>
   <circle cx="408" cy="92" r="49" fill="#ffe393"/><circle cx="408" cy="92" r="56" stroke="#fff2be" stroke-width="1.2" fill="none"/>
   <use href="#ctCloud" x="-24" y="118"/><use href="#ctCloud" transform="translate(379 123) scale(.92)"/>
   <use href="#ctCloud" transform="translate(50 179) scale(.58)"/>
   <g fill="none" stroke="#346169" stroke-width="2.1" stroke-linecap="round"><path d="M76 66q10-3 13 5q4-10 15-11M99 82q8-3 10 3q3-7 10-8M358 56q6-2 9 3q2-6 9-8"/></g>
   <path d="M-130 244L-40 154 56 246 129 186 223 248 328 184 369 226 420 183 490 226 573 166 665 218V494H-130Z" fill="#b1d6c4"/>
   <path d="M-122 289Q94 162 200 300Q291 204 474 270L635 179V465H-122Z" fill="#85bfb4"/>`;
 }
 function city(){
  const towers=[[-70,172,102],[23,236,68],[87,202,63],[342,220,58],[387,257,78],[452,190,80],[519,225,95]];
  return `${towers.map(([x,y,w],i)=>`<g transform="translate(${x} ${y})"><path d="M8 4V-13H28V4M17-12V-30" stroke="#6ba1a1" fill="#82b9b1" stroke-width="3"/>
    <rect width="${w}" height="260" fill="${['#81babc','#72afb0','#86bebb'][i%3]}"/>
    <rect width="${w-14}" height="257" y="3" fill="url(#ctGlass)"/><rect width="14" x="${w-14}" height="260" fill="#437d87" opacity=".31"/></g>`).join('')}
   <path d="M-100 281Q-22 262 12 317Q55 271 87 322Q148 283 185 350H320Q343 314 385 327Q425 265 470 308Q530 255 606 296V620H-100Z" fill="#508e81"/>
   <path d="M-100 360Q-30 267 60 365Q90 319 140 345Q258 394 370 356Q423 306 470 341Q520 308 606 318V590H-100Z" fill="#256766"/>`;
 }
 const student=`<g ${lines} stroke-width="3">
   <path fill="#ffce91" d="M-21 99l-1 22h15l3-21M8 97l1 24h14l-2-24"/>
   <path fill="#fff9e7" d="M-22 105h14l-1 12h-14zM8 105h14v13H9Z"/>
   <path fill="#224d51" d="M-26 45H20L25 99H5L-2 67-5 99H-26Z"/>
   <path fill="#fff7da" d="M-23 114q7 5 14 0l3 10h-30q-2-7 13-10ZM8 114q6 5 14 0q11 1 11 10H8Z"/>
   <path d="M-35 122h28M9 122h23" fill="none"/>
   <path d="M-31 2Q-48 4-44 28L-43 42Q-42 50-28 47L-19 9Z" fill="#419793"/>
   <path d="M-35 35l1 14q7 15 11-6l1-8M24 37v13q6 13 12-2V37" fill="#ffca91"/>
   <path d="M-8-8Q-23-10-29 7l-10 34 15 4 4-13-4 23q20 6 45-1l-1-25 3 13 16-2-6-30Q30 0 18-4Z" fill="${gold}"/>
   <path d="M-21-3q5 16 32 14L5-2ZM-22 7l-6 21 7 4M-10 37l17-1 7 11h-30Z" fill="#ff9e27"/>
   <path fill="#ffca91" d="M-10-25v20q2 13 17 8l4-18Z"/>
   <path d="M-25-39Q-17-67 16-55Q32-51 29-25l4 7-6 2Q23 0-2-6Q-9-6-16-16Q-31-14-28-28Z" fill="#ffce96"/>
   <path d="M-24-23Q-32-23-36-43l5 1-4-12 8 2q4-16 22-12l-2-6q16 0 23 10 14-4 19 14l-3 6q-14 5-27-7l5 12q-13 0-20-10l-5 21-6-6q-8-3-3 7Z" fill="#193f46"/>
   <path d="M-22-53l5-4m5 3 6-4" fill="none" stroke="#47716e"/>
   <ellipse cx="17" cy="-28" rx="2.4" ry="3.8" fill="${ink}" stroke="none"/>
   <path d="M14-36l5-1m-2 21 5 1" stroke-width="2" fill="none"/>
   <ellipse cx="9" cy="-20" rx="5.5" ry="3" fill="#f78d61" stroke="none"/>
   <path d="M-25-5q11 1 9 35l-6 1q0-23-7-30ZM18-1q-5 0-4 30l7 1q-2-20 3-28Z" fill="#338880"/>
  </g>`;
 function elevator(){
  return `${city()}
  <path d="M124-300V630M334-300V630" stroke="#437c7c" stroke-width="8"/><path d="M124-300V630M334-300V630" stroke="#d9f4db" stroke-width="3"/>
  <g id="ctLift">
   <g ${lines}>
    <path d="M214-245V102M229-245V102M244-245V102" fill="none" stroke-width="4"/>
    <rect x="194" y="73" width="70" height="22" rx="6" fill="#316566"/>
    <rect x="121" y="113" width="216" height="211" rx="6" fill="#417778"/>
    <rect x="132" y="84" width="194" height="273" rx="20" fill="${red}" stroke-width="4"/>
    <path d="M137 107q0-18 18-18h146" fill="none" stroke="#ffb16d" stroke-width="4"/>
    <rect x="146" y="118" width="166" height="219" rx="8" fill="#ffda9c"/>
    <path d="M148 124l20 20v168l-20 22ZM310 124l-20 20v168l20 22Z" fill="#e89762" stroke-width="2"/>
    <rect x="168" y="139" width="122" height="173" rx="4" fill="#fff2c8" stroke-width="2"/>
    <rect x="176" y="148" width="106" height="103" rx="8" fill="#a9dfe0" stroke-width="2"/>
    <path d="M178 202l40-52h19l-59 81ZM230 249l49-68v12l-42 56Z" fill="#ebffff" opacity=".65" stroke="none"/>
    <rect x="207" y="92" width="44" height="19" rx="5" fill="${ink}"/>
    <path d="M222 106l7-9 7 9" stroke="#ffdc83" stroke-width="3" fill="none"/>
    <rect x="151" y="203" width="12" height="48" rx="5" fill="#fff7dc" stroke-width="2"/>
    <path d="M157 211v1m0 9v1m0 9v1m0 9v1" stroke-width="4" fill="none"/>
    <rect x="184" y="307" width="90" height="17" rx="6" fill="#217a73"/>
    <rect x="188" y="304" width="82" height="9" rx="4" fill="#d7efda" stroke-width="2"/>
    <path d="M215 319h28" stroke="#ffdb86"/>
    <path d="M152 347h16m123 0h16" stroke="#ffd29a"/>
   </g>
   <g transform="translate(229 209) scale(.78)">${student}</g>
   <g ${lines} stroke-width="2"><path d="M98 281v-25m-14 8v-33m14 13v-9M346 172v-25m10 41v-16" stroke="#fffbe4" fill="none"/></g>
   <g transform="translate(399 264)">
    <path id="ctVec" d="M0 0V-86" stroke="#166054" stroke-width="6" stroke-linecap="round"/>
    <path id="ctHead" d="M-12 4L0-15 12 4Z" fill="#166054" transform="translate(0 -86)"/>
    <rect x="-51" y="12" width="102" height="38" rx="19" fill="#fffff4" stroke="#24534d" stroke-width="1.6"/>
    <text id="ctSpeed" text-anchor="middle" y="37" font-size="19" font-weight="bold" fill="${ink}">4.0 m/s</text>
   </g>
  </g>`;
 }
 function tracks(curve){
  const paths=['M59 142C93 315 213 315 446 315','M59 142C245 156 380 209 446 315'];
  const pts=[[268,310],[280,197]];
  return `<path d="M-70 339Q110 300 241 355T555 303V510H-70Z" fill="#66a993"/>
   <path d="M-70 366Q130 330 223 369T555 319V510H-70Z" fill="#438578"/>
   ${curve?'':`<g stroke="${ink}" stroke-width="2" stroke-dasharray="5 7"><path d="M40 142H460M40 315H460"/></g>`}
   ${curve?`<rect x="34" y="120" width="432" height="235" rx="17" fill="#fff7dc" opacity=".86"/>
   ${[5,10].map((r,i)=>{
     const x=142+i*213,k=r*15,dy=Math.sqrt(k*k-72*72),y=291-k+dy;
     return `<path d="M${x-72} ${y}a${k} ${k} 0 0 0 144 0" fill="none" stroke="${ink}" stroke-width="7"/>
      <path d="M${x} 284V${291-k}" stroke="${ink}" stroke-width="2" stroke-dasharray="5 6"/>
      <circle cx="${x}" cy="${291-k}" r="4" fill="${ink}"/><rect x="${x-16}" y="267" width="32" height="19" rx="4" fill="${i?red:gold}" ${lines}/>
      ${txt(x,326,`${i?'乙':'甲'} · ${r} m`)}`
   }).join('')}${txt(130,164,'谷底局部',15)}`:
   paths.map((p,i)=>`<path id="ctPath${i}" d="${p}" fill="none" stroke="${ink}" stroke-width="11" stroke-linecap="round"/>
   <path d="${p}" fill="none" stroke="${i?red:gold}" stroke-width="6"/>${txt(pts[i][0],pts[i][1]-20,i?'乙':'甲',21)}`).join('')+
   `<circle cx="59" cy="128" r="13" fill="${gold}" ${lines}/><circle cx="446" cy="301" r="13" fill="${red}" ${lines}/>
   <path d="M30 142V315m-6-173h12m-12 173h12" stroke="${ink}" stroke-width="2"/>${txt(52,234,'5 m')}`}`;
 }
 function circuit(){
  return `<rect x="40" y="115" width="420" height="218" rx="25" fill="#fff7de" stroke="${ink}" stroke-width="3"/>
  <g ${lines} stroke-width="4" fill="none"><path d="M102 206V151H400V298H102V226M247 151V298"/>
  <path d="M81 206h42M92 226h20" stroke-width="5"/><rect x="231" y="189" width="32" height="71" rx="8" fill="${gold}"/>
  <rect x="384" y="201" width="32" height="59" rx="8" fill="#76c6bb"/><path d="M400 151v39" stroke="#fff7de" stroke-width="10"/>
  <path id="ctSwitch" d="M400 190l-31-31" stroke="${red}" stroke-width="6"/>
  ${[[247,151],[247,298],[400,151],[400,190]].map(([x,y])=>`<circle cx="${x}" cy="${y}" r="5" fill="${ink}"/>`).join('')}</g>
  ${txt(150,224,'6 V',24)}${txt(71,196,'+')}${txt(70,234,'−')}${txt(199,232,'6 Ω',22)}${txt(350,232,'3 Ω',22)}`;
 }
 function book(){
  return `<g transform="translate(82 82) rotate(-8 160 130)" ${lines}>
   <rect x="19" y="24" width="294" height="238" rx="13" fill="#22665f"/><rect x="12" y="10" width="295" height="241" rx="12" fill="#ffd990"/>
   <rect x="10" y="0" width="295" height="239" rx="11" fill="#fffcef"/>
   ${Array.from({length:8},(_,i)=>`<path d="M35 ${43+i*23}h245" stroke="#a8ccc4" stroke-width="1.5"/><rect x="0" y="${18+i*27}" width="25" height="9" rx="4" fill="#5fa9a3" stroke-width="2"/>`).join('')}
   <path d="M52 183h170L52 99Z" fill="#c4e2cb"/><rect x="85" y="91" width="47" height="28" rx="3" transform="rotate(26 85 91)" fill="${red}"/>
   <path d="M52 168h15v15M178 183a44 44 0 0 1 4.55-19.5" fill="none" stroke="#17665b"/>
   <g transform="translate(310 19) rotate(34)"><rect width="24" height="184" rx="4" fill="${gold}"/><path d="M0 19h24V4Q24 0 20 0H4Q0 0 0 5Z" fill="${red}"/><path d="M0 184l12 34 12-34Z" fill="#ffdaac"/><path d="M10 210l2 8 2-8Z" fill="${ink}"/><path d="M8 24V178" stroke="#fff2c0"/></g>
   </g>`;
 }
 function picture(type){
  const figures={lift:elevator,energy:()=>tracks(false),curve:()=>tracks(true),ohm:circuit,paper:book};
  return `<svg class="ct-world" viewBox="0 0 500 450" aria-hidden="true" preserveAspectRatio="xMidYMid meet">${landscape()}${figures[type]()}</svg>`;
 }
 function thumb(type){
  const motif={
   lift:`<path d="M23 2v10m8-10v10"/><rect x="12" y="11" width="30" height="36" rx="6" fill="${red}"/><rect x="17" y="17" width="20" height="24" rx="2" fill="#fff4d6"/><path d="M27 34V23m-5 5 5-5 5 5"/>`,
   energy:`<path d="M7 16Q17 43 46 42H7Z" fill="#f7b53e"/><circle cx="26" cy="19" r="9" fill="${red}"/><path d="M10 5l4 4m-9 1 4 4" />`,
   curve:`<path d="M4 14q16 58 46 0" fill="#b6dbff" stroke-width="3"/><circle cx="25" cy="33" r="7" fill="${gold}"/><path d="M25 24V7m-5 5 5-5 5 5"/>`,
   ohm:`<path d="M20 37c0-8-9-9-9-19a16 16 0 0 1 32 0c0 10-9 11-9 19Z" fill="${gold}"/><path d="M19 37h16m-15 5h14m-11 5h8M27 36V23l-6-5m6 5 6-5"/>`
  };
  return `<svg width="47" height="47" viewBox="0 0 54 54" fill="none" stroke="${ink}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${motif[type]}</svg>`;
 }
 return {picture,thumb};
})();

const coach=(()=>{
 const sets={
  lift:{name:'运动与力',place:'观光电梯',ref:'lift',caption:'上行减速 · 慢放',
   first:{
    title:'电梯上行，秤会怎么变？',
    stem:'小宇站在电梯的测力台上，相对台面静止。电梯向上行驶，1 秒内速度从 4 m/s 均匀减到 2 m/s。这一秒内，和电梯静止时相比，测力台的示数会怎样？',
    choices:['变大','变小','不变'],answer:1,
    hints:['把开始和结束时的速度画成两支箭头。它们分别朝哪边，哪支更长？','要让向上的箭头变短，需要加上一支什么方向的箭头？','只画小宇受到的力。要让合力向下，向上的支持力和向下的重力谁更大？'],
    steps:[['速度朝上，变化朝哪边？','从地面看，小宇随电梯一起运动。向上为正，末速度减初速度，再除以用时：a=(2−4)/1=−2 m/s²。负号说的是加速度向下。'],['只给人画受力图','假设小宇不扶墙，也不拉扶手。台面向上的支持力记作 N，向下的重力是质量 m 乘当地重力加速度大小 g。按牛顿第二定律，合力等于质量乘加速度，所以 N−mg=ma。'],['读懂测力台','静止时合力为零，N=mg。现在合力向下，N 就要小于 mg。人压台面和台面推人是一对相互作用力，大小相等，所以读数变小，重力却没变。']],
    rule:'决定示数的是竖直加速度，不是人往哪儿走。',
    lab:['末速度',0,8,2,'m/s','仍从 4 m/s 开始，历时 1 秒。设质量 50 kg，g 取 10 m/s²。',x=>`示数 ${500+50*(x-4)} N · ${x<4?'小于':x>4?'大于':'等于'}静止时的 500 N`]},
   next:{
    title:'摄像机会触发警报吗？',stem:'竖直的绳吊着 2 kg 的摄像机下降，触地前 1 秒内速率从 3 m/s 均匀减到 1 m/s。拉力超过 22 N 时红灯会亮。这一秒会亮吗？忽略空气阻力，g 取 10 m/s²。',
    choices:['会亮','不会亮','无法判断'],answer:0,
    hints:['向上为正，把两个速度写成带符号的数。','从 −3 变成 −1，速度的变化量是什么方向？','摄像机只受拉力和重力。合力需要多大？'],
    steps:[['确定方向','向上为正，下降时速度为负。加速度 a=[−1−(−3)]/1=+2 m/s²。速度向下，加速度却向上。'],['算绳子的拉力','忽略空气阻力，只有向上的绳拉力 T 和向下的重力 mg。质量 m=2 kg，按题给的 g 近似算出重力为 20 N。要使摄像机向上加速，拉力还要多出 ma=4 N，故 T=24 N，超过 22 N。']],
    rule:'绳子代替了台面。先看速度如何变化，再判断需要多大的力。'}},
  energy:{name:'机械能',place:'双轨滑道',ref:'energy',caption:'两条轨道 · 等高出发',
   first:{
    title:'一开始更陡，到终点就更快吗？',stem:'两个相同的小滑块从高出终点 5 m 的地方由静止滑下。甲先陡后缓，乙先缓后陡。滑块始终贴着固定的光滑轨道运动，不计空气阻力。到达终点时，谁的速率更大？',
    choices:['甲更快','乙更快','一样快'],answer:2,
    hints:['问的是谁先到，还是谁到达时更快？','分别标出起点和终点。两次下降的高度一样吗？','支持力始终垂直运动方向，谁在做功？它做的功和哪个量有关？'],
    steps:[['看整个过程','光滑表示不计摩擦，也忽略了空气阻力。轨道固定，支持力始终垂直于每一小段位移，不做功。因此只有重力在改变动能。'],['把落差换成速率','设质量为 m，当地重力加速度大小为 g。下降竖直高度 h，重力做功 mgh。初动能为零，这些功全变成末动能 ½mv²。两边约去 m，取正根得末速率 v=√(2gh)。'],['比较两个终点','两边 h 都是 5 m，g 也相同，所以末速率相同。途中各处的速率却未必相同，不能据此判断同时到达。']],
    rule:'只有重力做功时，给定初速，下降高度决定末速率。',
    lab:['共同落差',1,10,5,'m','两条轨道一起改变起点高度，g 取 10 m/s²。',x=>`两者末速率都是 ${Math.sqrt(20*x).toFixed(2)} m/s`]},
   next:{
    title:'长绳上的摆球更快吗？',stem:'两个小球分别系在一长一短的不可伸长轻绳上，都从比各自最低点高 5 cm 的位置静止释放。绳长均大于 5 cm，始终绷紧，悬点固定，不计阻力。经过各自最低点时，谁的速率更大？',
    choices:['长绳的球','短绳的球','一样大'],answer:2,
    hints:['比较的是最低点速率，不是摆动周期。','绳的拉力和球的运动方向是什么关系？','两球从静止开始，各自下降了多高？'],
    steps:[['判断谁做功','悬点固定、绳长不变，球沿圆弧走。拉力沿半径，每一小段位移沿切线，两者垂直，所以拉力不做功。忽略阻力后只有重力做功。'],['比较下降高度','两球都从静止释放，减少的重力势能 mgh 等于得到的动能 ½mv²。约去质量 m 得 v²=2gh。两球的 g 相同，竖直落差 h 都是 5 cm=0.05 m，因此最低点速率相等。']],
    rule:'绳长和轨道形状都不是这里的关键。先检查有没有其他力做功。'}},
  curve:{name:'圆周运动',place:'谷底过弯',ref:'vertical',caption:'谷底局部 · 半径对比',
   first:{
    title:'弯得更急，推得更用力？',stem:'两个 1 kg 的滑块都从高出谷底 5 m 处静止滑下。固定光滑轨道在谷底的半径分别为甲 5 m、乙 10 m。忽略阻力，g 取 10 m/s²。在谷底，哪边的支持力更大？',
    choices:['甲更大','乙更大','一样大'],answer:0,
    hints:['先只看谷底这一刻，圆心在哪个方向？谁提供向心力？','要求向心加速度 v²/R，除了半径还缺什么？','从释放到谷底只有重力做功。两边的 v² 分别是多少？'],
    steps:[['从所求量倒推','滑块沿轨道过谷底，圆心在上方。支持力 N 向上、重力 mg 向下。以向上为正，转弯需要的加速度是速率平方除以半径 R，故 N−mg=mv²/R。向心力不是第三个力。'],['回到下滑过程','轨道固定且光滑，支持力不做功，也没有阻力损耗。从静止出发，重力势能的减少量 mgh 等于末动能 ½mv²。竖直落差 h=5 m，两者 v²=2gh=100 m²/s²。'],['再看谷底瞬间','质量 m 都是 1 kg。支持力既要抵消重力，还要提供向上的合力。甲为 10+100/5=30 N，乙为 10+100/10=20 N。']],
    rule:'速率把两段推理连起来：能量看过程，受力看瞬间。',
    lab:['甲的半径',5,20,5,'m','保持落差与质量不变，乙的半径固定为 10 m。',x=>`甲 ${(10+100/x).toFixed(1)} N，乙 20 N · ${x===10?'相等':x<10?'甲更大':'乙更大'}`]},
   next:{
    title:'绳子能撑到最低点吗？',stem:'长 2 m 的不可伸长轻绳一端固定，另一端系着 1 kg 的小球。绳拉直并与竖直向下方向成 60° 时，从静止释放小球。绳最多承受 18 N，忽略空气阻力，g 取 10 m/s²。球能在绳不断的情况下摆到最低点吗？',
    choices:['能','不能','无法判断'],answer:1,
    hints:['先假设球能到达最低点，画出这一刻的受力图。','最低点拉力要抵消重力，还要提供向心力。缺什么量？','下降高度为 2 × (1 − cos60°) m。用它求最低点的速率。'],
    steps:[['先假设绳不断','绳长 L=2 m。释放时球在悬点下方 Lcos60°，最低点在下方 L，所以竖直落差 h=L(1−cos60°)=1 m。'],['落差给出速率','绳长不变，拉力沿半径，垂直于球的运动方向，不做功。忽略阻力，从静止开始，mgh=½mv²，故 v²=2gh=20 m²/s²。'],['检验假设','最低点向上是圆心方向。质量 m=1 kg，绳拉力 T 减重力后才是向心力：T−mg=mv²/L。需要 T=10+20/2=20 N，超过 18 N。拉力从释放时的 mg cos60°=5 N 连续增大，会在到达前超过上限。']],
    rule:'从轨道换成细绳，先找速率，再判断约束力能否满足要求。'}},
  ohm:{name:'直流电路',place:'展柜灯路',ref:'ohm',caption:'理想恒压电源',
   first:{
    title:'多一条路，电流会分走吗？',stem:'一个 6 Ω 的电阻直接接在理想的 6 V 电源上。闭合开关，再并联一个 3 Ω 电阻。原来通过 6 Ω 电阻的电流会怎样？',
    choices:['变大','变小','不变'],answer:2,
    hints:['问的是总电流，还是一条支路上的电流？','沿着导线看，原电阻两端接在哪里？开关闭合后变了吗？','用 I = U/R。对原电阻来说，U 和 R 哪个变了？'],
    steps:[['圈出研究对象','忽略导线电阻，理想电源的端电压不随总电流改变。并联的两条支路接在同一对端点上，原电阻两端仍是 6 V。'],['用欧姆定律','对定值电阻，电压 U 与电流 I 的比值就是电阻 R，所以 I=U/R。原支路一直是 6 V÷6 Ω=1 A。新支路多出 6 V÷3 Ω=2 A，电源提供的总电流变成 3 A。']],
    rule:'这里保持不变的是电压。换成有内阻的电源，不能照搬这个结论。',
    lab:['新支路电阻',1,12,3,'Ω','只改新增电阻，电源仍保持 6 V。',x=>`原支路 1 A · 总电流 ${(1+6/x).toFixed(2)} A`]},
   next:{
    title:'另一条灯带会更亮吗？',stem:'展柜的两条灯带并联在理想恒压电源上，灯带可视作定值电阻，亮度由各自的电功率决定。关掉其中一条，剩下那条的亮度会怎样？',
    choices:['变亮','不变','变暗'],answer:1,
    hints:['剩下的灯带两端接在哪里？','它两端电压和自身电阻有变化吗？','用 P = U²/R 比较它消耗的电功率。'],
    steps:[['看留下的支路','并联时两条灯带都直接接到理想恒压电源两端。忽略导线电阻，断开另一支路后，留下这条灯带的电压 U 不变。'],['比较功率','电压表示每单位电荷转移的能量，电流表示每秒通过的电荷量，两者相乘就是每秒消耗的电能，即功率 P=UI。按题设把灯带当作定值电阻，代入 I=U/R 得 P=U²/R。电压和电阻都没变，所以功率和亮度不变。']],
    rule:'先分清支路和整体，再找被电源固定的量。'}},
  paper:{name:'学校作业',place:'作业原题',caption:'用手边的作业就好',
   first:{title:'从你有把握的那一步开始',stem:'挑一道本来就要订正的题，先遮住解析。画图、口述或在纸上列式都可以，不用把题抄进来。',
    hints:['最后要弄清什么？用自己的话说一遍。','哪句话可以帮你画图、确定研究对象或标出已知量？','只看课堂例题的第一步。它依赖什么条件？这道题里也有吗？'],
    steps:[['对照原题','指一指题目中让你决定这样做的那句话。'],['对照课堂讲解','找出第一处不同。是条件理解、方法选择，还是运算？方法不同但理由充分也可以。']],
    rule:'换掉一个条件，你写下的第一步还成立吗？'},
   next:{title:'换个问法，从哪里开始？',stem:'用今天作业里另一道相似但问法不同的题，不翻旧答案。哪个已知条件能帮你走出第一步？没有合适的题就先放一放。',
    hints:['先圈出这次要找的量。','有哪些已知量可以和它连起来？','只看上次的思路。那条原理的前提在这次仍然成立吗？'],
    steps:[['对照课堂讲解','独立写出自己的第一步后，再看老师的讲解。'],['回想两题','两题里哪些物体变了，哪些关系保持不变？']],
    rule:'能说出为什么用同一条原理，比认出相同的题型更重要。'}}
 };
 const blocks=['能自己讲清','读题或画图','选择原理','连接两步','计算与单位','还不确定'];
 const advice=['下一次让他自己开始，能说清依据就不再加题。','下次只问“研究的是谁，题里给了什么？”请他自己标出来。','下次先别报公式。让他指出哪句话满足了定律的前提。','下次从所求量往回问：“还缺什么量？在哪一步能找到？”','保留他的思路，只请他检查第一处符号、单位或计算。','先听他讲，等到第一次停顿，再问要不要一点提示。'];
 const pointers=['能讲清理由就收尾，不必再做一遍。','画个小图，标明研究对象和题目给的量。','指出题里哪句话让这条定律成立。','从要找的量倒推一步：还缺什么量？','保留你的思路，只查符号、单位和运算。','想一想刚才第一次犹豫的地方。说不准也没关系。'];
 const labels={lift:'电梯题',energy:'滑道题',curve:'谷底题',ohm:'电路题'};
 const reviewLabels={lift:'摄像机题',energy:'摆球题',curve:'绳子题',ohm:'灯带题'};
 let trial=null;
 const fresh=()=>({hint:0,pick:-1,note:'',opened:false,block:5,done:0});
 function create(kind){
  const at=Date.now();
  return {id:'r'+at.toString(36)+'-'+Math.random().toString(36).slice(2,10),kind,at,first:fresh(),ref:sets[kind].ref||'',label:'',review:null};
 }
 function read(data,require){
  require(record(data)&&Array.isArray(data.items)&&validTime(data.at));
  const seen=new Set();
  function attempt(s,q){
   const between=(n,a,b)=>Number.isInteger(n)&&n>=a&&n<=b;
   require(record(s)&&between(s.hint,0,3)&&between(s.pick,-1,(q.choices||[]).length-1)&&typeof s.opened==='boolean'&&between(s.block,0,blocks.length-1)&&validTime(s.done)&&(!s.done||s.opened)&&typeof s.note==='string'&&s.note.length<=240);
   const {hint,pick,note,opened,block,done}=s;return {hint,pick,note,opened,block,done};
  }
  const items=data.items.map(r=>{
   require(record(r)&&known(sets,r.kind)&&typeof r.id==='string'&&/^r[a-z0-9-]{1,40}$/.test(r.id)&&!seen.has(r.id)&&validTime(r.at)&&(!r.ref? r.ref==='':known(T,r.ref))&&typeof r.label==='string'&&r.label.length<=80);
   seen.add(r.id);
   const {kind,id,at,ref,label,parent=''}=r,first=attempt(r.first,sets[kind].first);
   require(typeof parent==='string'&&parent.length<=240);
   require(r.review===null||first.done>0);
   return {kind,id,at,ref,label,parent,first,review:r.review===null?null:attempt(r.review,sets[kind].next)};
  });
  require(seen.has(data.active));
  const backId=items.find(x=>x.id===data.backId&&x.kind!=='paper')?.id;
  return {items,active:data.active,at:data.at,backId};
 }
 function merge(a,b){
  if(!a)return b;
  const byId=new Map(a.items.map(r=>[r.id,r]));
  for(const r of b.items)if(!byId.has(r.id)||byId.get(r.id).at<r.at)byId.set(r.id,r);
  return {...(a.at>=b.at?a:b),items:[...byId.values()]};
 }
 function newBook(kind){
  const r=create(kind);
  return {items:[r],active:r.id,at:0};
 }
 const book=()=>trial||(state.coach??=newBook('lift'));
 const current=()=>book().items.find(x=>x.id===book().active);
 const work=r=>r.review||r.first;
 const question=r=>sets[r.kind][r.review?'next':'first'];
 const isDue=r=>r.first.done&&!r.review&&today()>=today(3,r.first.done);
 const name=r=>r.kind==='paper'?esc(r.label.trim()||T[r.ref]?.name||'作业原题'):sets[r.kind].place;
 const dateText=r=>today(3,r.first.done).replace(/^\d{4}-(\d+)-(\d+)$/,(_,m,d)=>`${+m} 月 ${+d} 日`);
 const pressed=v=>`aria-pressed="${v}"`;
 const button=(task,label,cls='',v='',attrs='')=>act('ct'+task,label,'ct-button '+cls,v,attrs);
 function persist(){
  if(trial)return;
  book().at=current().at=Date.now();save();
 }
 // 浏览器历史只记本机记录的索引和步骤，不放作答内容，也不改变分享地址。
 function remember(push=false){
  const r=current(),a=work(r);
  const view={item:r.id,review:!!r.review,opened:a.opened,trial:!!trial,backId:book().backId};
  if(push)window.history.pushState(view,'');
  else window.history.replaceState(view,'');
 }
 function restore(view){
  if(!view?.trial)trial=null;
  if(!view?.item||view.trial!==!!trial)return;
  const b=book(),r=b.items.find(x=>x.id===view.item);
  if(!r)return;
  const a=work(r);
  // 已收尾的记录不可因后退而重置，也不把首题的状态套在陌生题上。
  const changeStep=!a.done&&view.review===!!r.review&&a.opened!==view.opened;
  if(!changeStep&&b.active===r.id&&b.backId===view.backId)return;
  if(changeStep){a.opened=view.opened;r.at=Date.now()}
  b.active=r.id;b.backId=view.backId;
  if(!trial){b.at=Date.now();save()}
 }
 function returnTarget(){
  const b=book();
  return b.items.find(x=>x.kind!=='paper'&&x.id===b.backId)||b.items.findLast(x=>x.kind==='lift');
 }
 function openItem(r){
  const prev=current();
  if(!r){toast('未找到这条陪练记录，请重新选择');return}
  const b=book();
  if(r.kind==='paper'&&prev.kind!=='paper')b.backId=prev.id;
  b.active=r.id;b.at=Date.now();
  if(!trial)save();
  if(r!==prev)remember(true);
  render();
 }
 function choose(kind,force=false){
  let r=!force&&book().items.filter(x=>x.kind===kind).reverse().sort((a,b)=>b.at-a.at)[0];
  if(!r){r=create(kind);book().items.push(r)}
  openItem(r);
 }
 function returnToExample(){
  const r=returnTarget();
  if(r)openItem(r);else choose('lift');
 }
 const logo=`<svg width="41" height="41" viewBox="0 0 44 44" aria-hidden="true"><circle cx="22" cy="22" r="16" fill="#f9aa38"/><circle cx="22" cy="22" r="12" fill="#ff733e"/><g fill="none" stroke="#124747" stroke-width="2.3"><ellipse cx="22" cy="22" rx="22" ry="7" transform="rotate(-36 22 22)"/><ellipse cx="22" cy="22" rx="21" ry="7" transform="rotate(67 22 22)"/></g><circle cx="22" cy="22" r="4.5" fill="#fffbef"/><circle cx="36" cy="8" r="3.6" fill="#124747"/></svg>`;
 function menu(){
  $('#top').innerHTML=`<div class="ct-wrap ct-header"><a class="ct-logo" href="${hrefFor('think')}">${logo}物理漫游</a>
   <nav aria-label="物理导航">${[['think','Compass','想通一题'],['map','Map','知识地图'],['labs','FlaskConical','互动实验'],['journal/notes','BookMarked','学习手记']].map(([page,icon,label],i)=>`<a href="${hrefFor(page)}" ${i===0?'class="current" aria-current="page"':''}>${icons(icon,18)}${label}</a>`).join('')}</nav>
   <div class="ct-tools">${button('Parent',icons('MessageSquareText',18)+'家长陪练','ct-parent')}<a href="${hrefFor('campus')}" aria-label="学科总览" title="学科总览">${icons('LayoutGrid',21)}</a></div></div>`;
  $('#foot').innerHTML=`<div class="ct-wrap ct-foot"><span>${icons('Laptop',16)}${storeError?'临时记录':'记录仅保存在本机'}</span><div>${link('home','物理课程首页')}${link('bank','题库练习')}${act('prefs','设置与备份')}</div></div>`;
 }
 function scene(kind){
  const control={
   lift:`<div class="ct-player"><button type="button" id="ctPlay" aria-label="播放电梯慢动作">${icons('Play',17)}</button><input type="range" aria-label="电梯运动时间（秒）" id="ctTime" min="0" max="1" step="0.01" value="0"><output id="ctClock">0.0 / 1 s</output><button id="ctReplay" type="button" aria-label="重置电梯">${icons('RotateCcw',18)}</button></div>`,
   energy:button('Trace','对照两条轨迹 '+icons('Route',18),'ct-white'),
   ohm:button('Switch','闭合开关 '+icons('Bolt',18),'ct-white'),
   curve:'<span class="ct-caption">两滑块等质量，下降高度相同</span>',
   paper:'<span class="ct-caption">只订正这一道，不额外加题</span>'
  };
  if(kind==='paper'&&current().kind!=='paper')return `<div class="ct-art">${coachScenes.picture('paper')}<span class="ct-tag"><i></i>陌生情境</span><div class="ct-console"><span class="ct-caption">先独立判断，再核对理由</span></div></div>`;
  return `<div class="ct-art">${coachScenes.picture(kind)}<span class="ct-tag"><i></i>${sets[kind].caption}</span><div class="ct-console">${control[kind]}</div></div>`;
 }
 function paperControls(r){
  return `<div class="ct-fields"><label>学校学到哪里了？<select id="ctTopic"><option value="">还不确定，先看题</option>${chapters.map(c=>`<optgroup label="${titles[c.b]} · ${c.name}">${topics.filter(t=>t.ch===c.id).map(t=>`<option value="${t.id}" ${r.ref===t.id?'selected':''}>${t.name}</option>`).join('')}</optgroup>`).join('')}</select></label>
   <label>题号或短标题（选填）<input id="ctLabel" maxlength="80" value="${esc(r.label)}" placeholder="如：周三作业第 6 题"></label></div>`;
 }
 function prompts(r){
  const a=work(r),q=question(r);
  if(!a.hint)return '';
  return `<div class="ct-prompt" aria-live="polite">${q.hints.slice(0,a.hint).map((h,i)=>`<p><b>${i+1}</b>${h}</p>`).join('')}
   ${a.hint?`<small>${a.hint<3?'想到下一步就先做，不必继续看提示。':'还卡着也没关系。只看第一处不明白的地方就好。'}</small>`:''}</div>`;
 }
 function ask(r){
  const a=work(r),q=question(r);
  return `<div class="ct-ask"><div class="ct-kicker">${r.review?'换个情境 · 独立想想':r.kind==='paper'?'学校作业 · 跟着进度':'先预测'}<i></i>${r.review?'不看旧答案':r.kind==='paper'?'口述也可以':'再说说理由'}</div>
   <h2>${q.title}</h2><p class="ct-stem">${q.stem}</p>
   ${r.kind==='paper'&&!r.review?paperControls(r):''}
   ${q.choices?`<div class="ct-choices" role="group" aria-label="我的判断">${q.choices.map((s,i)=>button('Pick',`<span>${'ABC'[i]}</span>${s}`,'ct-pick',i,pressed(a.pick===i))).join('')}</div>`:''}
   <label class="ct-note">${icons('PenLine',17)}<input id="ctNote" maxlength="240" value="${esc(a.note)}" placeholder="说说理由，或在这里记一句（选填）" aria-label="我的理由，选填"></label>
   <div id="ctHints">${prompts(r)}</div>
   <div class="ct-actions">${button('Hint',icons('Lightbulb',18)+(a.hint===0?'给我一点提示':a.hint===3?'提示已看完':'再提示一步'),'ct-hint','',a.hint===3?'disabled':'')}
   ${button('Reveal',(r.kind==='paper'?'对照思路':'看看推理')+icons('ArrowRight',18),'ct-main')}</div></div>`;
 }
 function experiment(q){
  if(!q.lab)return '';
  const [label,min,max,v,unit,desc,compute]=q.lab;
  return `<section class="ct-lab"><h3>${icons('SlidersHorizontal',18)}只改一个条件</h3><p>${desc}</p>
   <label for="ctValue">${label}<strong id="ctNumber">${v} ${unit}</strong></label>
   <input id="ctValue" type="range" min="${min}" max="${max}" step="1" value="${v}" aria-label="${label}">
   <output id="ctReading" aria-live="polite">${compute(v)}</output></section>`;
 }
 function explain(r){
  const a=work(r),q=question(r),topic=T[r.ref];
  const result=q.choices?(a.pick<0?'先看第一步':a.pick===q.answer?'和你的判断一致':'你选了「'+q.choices[a.pick]+'」，看看差别在哪'):'和老师的讲解对照 · 自己核对';
  return `<div class="ct-review"><div class="ct-why">
   <div class="ct-kicker">${result}</div><h2>${q.choices?q.choices[q.answer]+'。':''}${q.rule}</h2>
   <details><summary>回看题目与我的想法 ${icons('ChevronDown',15)}</summary><p>${q.stem}</p>${a.note?`<p>我的理由：${esc(a.note)}</p>`:''}</details>
   <ol>${q.steps.map(([label,line])=>`<li><strong>${label}</strong><p>${line}</p></li>`).join('')}</ol>
   ${r.kind==='paper'&&topic?`<div class="ct-tip"><b>本课参考 · ${esc(topic.name)}</b>${formulaGuide(topic)}${hlText(topic.trap)}</div>`:''}
   ${button('Edit',icons('ArrowLeft',16)+(r.kind==='paper'?'返回作业题':'返回题目'),'ct-route')}
   ${topic?link('lesson/'+topic.id,icons('BookOpen',16)+' 回到原理 · '+topic.name+icons('ArrowUpRight',15),'ct-route'):''}</div>
   <aside>${experiment(q)}
   <div class="ct-self"><h3>刚才哪一步最难？</h3><p>只记这一次的感觉，不打分。</p>
   <div class="ct-blocks">${blocks.map((t,i)=>button('Block',t,'ct-block',i,pressed(i===a.block))).join('')}</div>
   <p id="ctAdvice" aria-live="polite">${pointers[a.block]}</p>
   ${button('Done','今天到这里 '+icons('Check',18),'ct-main')}</div></aside></div>`;
 }
 function observation(r,a){
  const q=a===r.first?sets[r.kind].first:sets[r.kind].next;
  const result=!q.choices?'作业自核':a.pick<0?'未选答案':a.pick===q.answer?'判断相符':'判断不同';
  return `${a.hint?'看了 '+a.hint+' 条提示':'未点提示'} · ${result} · 自评：${blocks[a.block]}`;
 }
 function summary(r){
  const a=work(r);
  return `<div class="ct-end"><div class="ct-endart">${coachScenes.picture('paper')}</div><div class="ct-endtext">
   <div class="ct-kicker">${icons('CircleCheck',18)} ${trial?'家长试用 · 不留记录':storeError?'暂存于此窗口':'已记入陪练记录'}</div>
   <h2>今天就到这里。</h2><p>${r.kind==='paper'?name(r):question(r).title}</p>
   ${r.review?`<p>上次：${observation(r,r.first)}<br>这次：${observation(r,r.review)}</p>`:`<p>${observation(r,a)}</p>`}
   <p>${pointers[a.block]}</p>
   ${!r.review?`<div class="ct-when">${icons('CalendarDays',20)}<span>${isDue(r)?'可以换一道题了':dateText(r)+' 起，换个情境再想想'}<small>替换一次原定复习，不用加题。</small></span></div>`:''}
   <div class="ct-endlinks">${isDue(r)||trial&&!r.review?button('Review',(trial?'试做三天后的题':'打开陌生题')+icons('ArrowRight',16),'ct-main',r.id):''}${button('Details','回看思路','ct-outline',r.id)}${button('Fresh',r.kind==='paper'?'换一道作业题':'再做原题','ct-outline')}</div></div></div>`;
 }
 function page(){
  const r=current(),a=work(r),dueItem=book().items.find(s=>s!==r&&isDue(s)),testing=r.review&&!a.opened;
  const target=r.kind==='paper'&&returnTarget();
  const backLabel=target?.review?reviewLabels[target.kind]:labels[target?.kind||'lift'];
  return `<div class="ct-wrap ct-page"><div class="ct-title"><div><h1>今天，想通<span>一道题<svg viewBox="0 0 120 12" aria-hidden="true"><path d="M3 9Q44 0 116 5L44 9" fill="none" stroke="#ffaf46" stroke-width="4" stroke-linecap="round"/></svg></span></h1>
   <span class="ct-time">${icons('Clock3',16)}约 8 分钟</span></div>
   ${r.kind==='paper'?button('Return',icons('ArrowLeft',18)+'返回'+backLabel,'ct-outline ct-return'):button('Choose',icons('NotebookPen',18)+'用学校作业','ct-outline','paper')}</div>
   ${trial?`<div class="ct-due">${icons('Eye',17)}家长试用 · 不写入陪练记录${button('Exit','退出试用 '+icons('X',15))}</div>`:dueItem&&!testing?`<div class="ct-due">${icons('CalendarDays',17)}有一道题可以换个情境再想想。${button('Review','打开陌生题 '+icons('ArrowRight',16),'',dueItem.id)}</div>`:''}
   <section class="ct-card" aria-label="一题陪练">${a.done?summary(r):a.opened?explain(r):`<div class="ct-split">${scene(testing?'paper':r.kind)}${ask(r)}</div>`}</section>
   <div class="ct-sub"><h2>${testing?'本次练习':'跟着学校进度'}</h2>${trial?button('Trial',icons('RotateCcw',16)+'重新试用'):button('History',icons('History',16)+'陪练记录'+icons('ChevronRight',15))}</div>
   ${testing?`<p>先自己试一试，再决定要不要提示。${trial?'':button('Later','下次再做','ct-route')}</p>`:`<div class="ct-list">${['lift','energy','curve','ohm'].map(k=>button('Choose',`${coachScenes.thumb(k)}<span><strong>${sets[k].name}</strong><small>${sets[k].place}</small></span>${icons(r.kind===k?'CircleCheck':'ChevronRight',18)}`,'ct-tile',k,pressed(r.kind===k))).join('')}</div>`}
   </div>`;
 }
 function parents(){
  const r=current(),a=work(r),q=question(r),next=sets[r.kind].next;
  showDialog('家长陪练',`<div class="reader ct-reader">
   <div class="ct-try">${trial?button('Exit','退出试用，回到学习记录','ct-outline'):button('Trial',icons('Play',16)+'试用完整流程 · 不留记录','ct-main')}</div>
   <b>${name(r)} · 最多 8 分钟</b>
   <h3>先听半分钟</h3><p>“我们就看这一道。你先讲到第一次拿不准的地方，想让我帮的时候告诉我。”</p>
   <h3>他求助时，一次只问一句</h3>${q.hints.map((h,i)=>`<p>${i+1}. ${h}</p>`).join('')}
   <div class="ct-tip">能说出一个有依据的下一步，或开始自己动笔，就停在这里。“好，你接着来。” 三次后仍卡住，只示范第一处困难，不再补题。</div>
   <details><summary>家长核对 · 听完再看 ${icons('ChevronDown',16)}</summary>${reason(q)}</details>
   ${!r.review?`<details id="ctPreview"><summary>预览三天后的陌生题 ${icons('ChevronDown',16)}</summary><p>仅预览，不会提前开始复习或记录作答。</p><h3>${next.title}</h3><p>${next.stem}</p>${reason(next)}</details>`:''}
   <h3>这次只留一句观察</h3><p>${a.done?observation(r,a)+'。'+advice[a.block]:'他自己想到了什么？我问到哪一步时，他又能继续了？不凭一道题下结论。'}</p>
   ${trial?'':`<label>家长观察（选填，保存在本机档案）<textarea id="ctParentNote" rows="2" maxlength="240" placeholder="如：会画受力图，问到速度变化时想通了。">${esc(r.parent||'')}</textarea></label>
   ${button('ParentSave','保存观察','ct-main')}`}</div>`,'ct-dialog');
 }
 function reason(q){
  return `${q.choices?`<b>${q.choices[q.answer]}</b>`:''}${q.steps.map(([k,s])=>`<p>${k}：${s}</p>`).join('')}<p>${q.rule}</p>`;
 }
 function history(){
  const list=book().items.filter(r=>r.at&&[r.label,r.ref&&r.kind==='paper',r.parent,work(r).hint,work(r).note,work(r).pick>=0,work(r).opened,r.review].some(Boolean)).sort((a,b)=>b.at-a.at);
  showDialog('陪练记录',`<div class="ct-reader"><p>记录自己用了多少帮助，不计入题库正确率。</p>${list.map(r=>`<div class="ct-row"><b>${name(r)} · ${r.review?'换情境':r.first.done?'已收尾':'思考中'}</b><p>${work(r).done?observation(r,work(r)):daystr(r.at)}${r.first.done&&!r.review?' · '+dateText(r)+' 起复习':''}</p><div>${button('Resume','打开','ct-outline',r.id)}${isDue(r)?button('Review','打开陌生题','ct-main',r.id):''}</div></div>`).join('')||'<p>暂时还没有记录。选一题开始想，随时可以停。</p>'}</div>`,'ct-dialog');
 }
 function details(id){
  const r=book().items.find(x=>x.id===id);
  showDialog(name(r),`<div class="ct-reader">${[r.first,r.review].filter(Boolean).map(a=>{
   const q=sets[r.kind][a===r.first?'first':'next'];
   return `<h3>${q.title}</h3><p>${q.stem}</p><div class="ct-tip">${observation(r,a)}${a.pick>=0?'<br>我的选择：'+q.choices[a.pick]:''}${a.note?'<br>我的想法：'+esc(a.note):''}</div>${reason(q)}`
  }).join('')}${r.ref?link('lesson/'+r.ref,'回到原理 · '+T[r.ref].name,'ct-route'):''}</div>`,'ct-dialog');
 }
 function mount(){
  const r=current(),a=work(r),q=question(r);
  remember();
  function fill(el){el.style.setProperty('--fill',100*(el.value-el.min)/(el.max-el.min)+'%')}
  if($('#ctNote'))$('#ctNote').oninput=e=>{a.note=e.target.value;persist()};
  if($('#ctTopic')){
   $('#ctTopic').onchange=e=>{r.ref=e.target.value;persist()};
   $('#ctLabel').oninput=e=>{r.label=e.target.value;persist()};
  }
  if($('#ctValue'))fill($('#ctValue'));
  if($('#ctValue'))$('#ctValue').oninput=e=>{
   const v=Number(e.target.value);
   fill(e.target);
   $('#ctNumber').textContent=v+' '+q.lab[4];$('#ctReading').textContent=q.lab[6](v);
  };
  if(!$('#ctTime'))return;
  const bar=$('#ctTime'),btn=$('#ctPlay');
  let raf=0;
  function draw(t){
   const v=4-2*t,h=21.5*v;
   bar.value=t;fill(bar);$('#ctClock').textContent=t.toFixed(1)+' / 1 s';
   $('#ctLift').setAttribute('transform',`translate(0 ${-21*(4*t-t*t)})`);
   $('#ctSpeed').textContent=v.toFixed(1)+' m/s';$('#ctVec').setAttribute('d','M0 0V-'+h);
   $('#ctHead').setAttribute('transform',`translate(0 -${h})`);
  }
  function stop(){
   cancelAnimationFrame(raf);raf=0;btn.innerHTML=icons('Play',17);btn.setAttribute('aria-label','播放电梯慢动作');
  }
  stopped=stop;
  bar.oninput=()=>{stop();draw(+bar.value)};
  $('#ctReplay').onclick=()=>{stop();draw(0)};
  btn.onclick=()=>{
   if(raf){stop();return}
   btn.innerHTML=icons('Pause',17);btn.setAttribute('aria-label','暂停电梯');
   const start=performance.now()-((+bar.value)%1)*4000;
   function frame(now){
    const t=Math.min(1,Math.max(0,(now-start)/4000));draw(t);
    if(t<1)raf=requestAnimationFrame(frame);else stop();
   }
   raf=requestAnimationFrame(frame);
  };
 }
 function startReview(id){
  const r=book().items.find(x=>x.id===id);
  if(!r||(!trial&&!isDue(r))||r.review||!r.first.done){toast('这道题暂时不需要复习');return}
  r.review=fresh();r.at=Date.now();openItem(r);
 }
 function showReasoning(opened){
  work(current()).opened=opened;persist();remember(true);render();
 }
 const actions={
  ctTrial:()=>{trial=newBook(current().kind);remember(true);render()},
  ctExit:()=>{trial=null;render()},
  ctChoose:k=>choose(k),ctFresh:()=>choose(current().kind,true),ctParent:parents,ctHistory:history,ctReview:startReview,
  ctReturn:returnToExample,
  ctEdit:()=>showReasoning(false),
  ctDetails:details,ctResume:id=>openItem(book().items.find(x=>x.id===id)),
  ctParentSave:()=>{current().parent=$('#ctParentNote').value;persist();closeDialog();toast(storeError?'观察暂存于此窗口':'已保存这次观察')},
  ctLater:()=>go('home'),
  ctPick:(v,b)=>{
   work(current()).pick=+v;persist();
   $$('.ct-pick').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
  },
  ctHint:(_,b)=>{
   const a=work(current());a.hint=Math.min(3,a.hint+1);persist();
   $('#ctHints').innerHTML=prompts(current());b.disabled=a.hint===3;
   b.innerHTML=icons('Lightbulb',18)+(b.disabled?'提示已看完':'再提示一步');
   $('#ctHints p:last-of-type').scrollIntoView({block:'nearest'});
  },
  ctReveal:()=>{
   const r=current();
   if(question(r).choices&&work(r).pick<0){
    showDialog('先试着说一句？',`<p>只要说出你能确定的第一步就好。不想猜也可以直接看推理。</p><div class="formrow">${act('close','再想一下','ct-button ct-outline')}${button('Skip','先看推理','ct-main')}</div>`);
   }else showReasoning(true);
  },
  ctSkip:()=>showReasoning(true),
  ctBlock:(v,b)=>{
   work(current()).block=+v;persist();
   $$('.ct-block').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
   $('#ctAdvice').textContent=pointers[+v];
  },
  ctDone:()=>{work(current()).done=Date.now();persist();render()},
  ctSwitch:(_,b)=>{
   const on=b.getAttribute('aria-pressed')!=='true';
   b.setAttribute('aria-pressed',String(on));$('#ctSwitch').setAttribute('d',on?'M400 190V151':'M400 190l-31-31');
   b.innerHTML=(on?'断开开关':'闭合开关')+icons('Bolt',18);
  },
  ctTrace:(_,b)=>{
   const i=b.dataset.track==='0'?1:0;b.dataset.track=i;
   for(const k of [0,1])$('#ctPath'+k).nextElementSibling.style.opacity=k===i?1:.15;
   b.innerHTML=(i?'突出甲轨道':'突出乙轨道')+icons('Route',18);b.setAttribute('aria-label',i?'当前突出乙，切换至甲':'当前突出甲，切换至乙');
  }
 };
 return {menu,page,actions,mount,read,merge,restore};
})();

// 课程和练习在浏览器内运行，学习档案只写入本机。
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const lev=['','基础','提高','挑战'];
const chapter=t=>chapters[t.ch-1],chapterName=t=>'第 '+spec.chapterLabel(t)+' 章';
const lessonQs=t=>questions.filter(q=>q.tid===t.id);
// 给新辨析题独立的 ID，原基础题仍可从题库、历史和已暂存的练习打开。
const practiceIds=t=>[t.firstCheck||t.id+'-1',t.id+'-2',t.id+'-3'];
const icons=(k,n=19,c='')=>`<svg width="${n}" height="${n}" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" class="icon ${c}">${ico[k]||ico.Circle}</svg>`;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pad=x=>String(x).padStart(2,'0');
const pct=(n,d)=>d?Math.round(n*100/d):0;
const combine=(a,b)=>Array.from(new Set([...a,...b]));
const shuffle=a=>{a=[...a];for(let n=a.length-1;n>=1;n--){let i=Math.floor(Math.random()*(n+1));[a[n],a[i]]=[a[i],a[n]]}return a};
function today(offset=0,at=Date.now()){let d=new Date(at);d.setDate(d.getDate()+offset);return d.getFullYear()+'-'+pad(d.getMonth()+1)+'-'+pad(d.getDate())}
function daystr(at){let d=new Date(at);return today(0,at)===today()?'今天 '+pad(d.getHours())+':'+pad(d.getMinutes()):d.getFullYear()+'年'+(d.getMonth()+1)+'月'+d.getDate()+'日'}

const route=()=>learnRoute().view;
const link=(where,txt,cls='')=>jumpLink(subject,where,txt,cls);
const act=(doit,txt,cls='',val='',attrs='')=>`<button type="button" data-act="${doit}" class="${cls}" ${val!==''?'data-v="'+esc(val)+'"':''} ${attrs}>${txt}</button>`;
const icoBtn=(doit,icon,label,v='',cls='',sz=20,atr='')=>act(doit,icons(icon,sz),'iconbtn '+cls,v,`title="${esc(label)}" aria-label="${esc(label)}" ${atr}`);
const blank=(i,h,p,btn='')=>`<div class="empty">${icons(i,34)}<h3>${h}</h3><p>${p}</p>${btn}</div>`;
const badge=(i,t,c='')=>`<span class="badge ${c}">${i?icons(i,14):''}${t}</span>`;
const levelChip=q=>`<span class="level level${q.level}">${lev[q.level]}</span>`;
function hlText(s){return esc(s).replaceAll('丨','|').replaceAll('｜','|').replace(/\^([αβθω])/g,'<sup>$1</sup>').replace(/\^\(([^)]+)\)/g,'<sup>$1</sup>')}
function math(t){return `<div class="formula">${t.formula.split('　　').map(f=>`<span>${hlText(f)}</span>`).join('')}</div>`}
function lawNotes(t){
 return `<dl class="law-notes"><dt>符号与单位</dt><dd>${hlText(t.symbols)}</dd><dt>为什么这样写</dt><dd>${hlText(t.reason)}</dd></dl>`;
}
const hasGuide=t=>t.when&&t.symbols&&t.reason;
function formulaGuide(t,full=false){
 if(!hasGuide(t))return math(t);
 const notes=full?lawNotes(t):`<details><summary>看符号、单位和依据 ${icons('ChevronDown',15)}</summary>${lawNotes(t)}</details>`;
 return `<div class="law-guide"><div class="law-when"><b>先看条件</b>${hlText(t.when)}</div>${math(t)}${notes}</div>`;
}
function supportSketch(){
 return `<figure class="support-sketch"><svg viewBox="0 0 350 164" role="img" aria-label="水平面和光滑斜面上的物块。支持力随接触面转动，始终垂直于面；重力一直竖直向下。">
 ${[0,-30].map((tilt,i)=>`<g transform="translate(${i?266:84} 79)">
  <g transform="rotate(${tilt})">
   <path d="M-69 18H69" stroke="#647d95" stroke-width="3"/>
   <rect x="-25" y="-18" width="50" height="35" rx="3" fill="#e2edfc" stroke="#6c92be"/>
   <path d="M0 0V-50m-5 8 5-8 5 8" stroke="#086e6b" stroke-width="3" fill="none"/>
   <path d="M0 2V17m0-10h10v10" fill="none" stroke="#086e6b" stroke-width="1.5"/>
  </g>
  <path d="M0 0V51m-5-8 5 8 5-8" stroke="#b34d19" fill="none" stroke-width="3"/>
  <circle r="3" fill="#223b56"/>
  <text x="${i?-28:0}" y="-58" fill="#086e6b">支持力</text>
  <text y="72" fill="#a23b0c">重力</text>
 </g>`).join('')}</svg><figcaption>只看方向：托面倾斜，支持力跟着转，重力仍竖直向下。</figcaption></figure>`;
}
function moleBridge(t,q){
 if(subject!=='chem'||topics.indexOf(t)>=topics.indexOf(T.mole))return '';
 const text=q?q.stem:lessonQs(t).map(item=>item.stem).join(' ');
 if(!/mol|摩尔/.test(text))return '';
 const concentration=text.includes('mol/L');
 return `<aside class="mole-bridge"><strong>先认单位 · mol</strong> 摩尔是物质的量的单位。就像一打是 12 个，1 mol 约有 6.02 × 10²³ 个。先说清数的是分子、原子、离子、电子还是化学式单位。${concentration?'浓度 c（mol/L）指每升溶液中有多少摩尔指定物质。用它的物质的量 n（mol）除以溶液体积 V（L），即 c = n/V。V 不是加水量。':'反应式配平后，系数比就是各物质反应或生成的摩尔数之比。'}
 ${link('lesson/mole','看摩尔图解 '+icons('ArrowRight',15),'textbtn')}</aside>`;
}
function countOxygen(atoms){
 const rows=[2,3].map((n,i)=>{
  const dots=n===2?[[-10,0],[10,0]]:[[-17,6],[0,-6],[17,6]];
  const clusters=[69,135,201].map(x=>`<g transform="translate(${x} 0)">
   ${atoms?'':`<rect x="-30" y="-22" width="60" height="44" rx="20" fill="#e3f4ed" stroke="#42917c" stroke-dasharray="4 2"/>`}
   ${dots.map(([a,b])=>`<circle cx="${a}" cy="${b}" r="9" fill="#ec7161" stroke="#a6322a" stroke-width="${atoms?2:1}"/>`).join('')}</g>`).join('');
  return `<g transform="translate(0 ${34+i*60})"><text x="19" y="6">${i?'O₃':'O₂'}</text>${clusters}<text x="271" y="6">${atoms?n*3+' 个':'3 组'}</text></g>`;
 }).join('');
 return [rows,128,atoms?'数红球：上排 6 个氧原子，下排 9 个。分子没有变，只换了计数对象。':'每个虚线圈是一个分子。两排各画 3 个分子作示意，每个红球是一个氧原子。'];
}
function squareGrowth(h){
 const d=h*30;
 return [`<g transform="translate(14 13)">
  <rect width="90" height="90" fill="#e3ecf9" stroke="#8ba8ce"/>
  <text x="45" y="51">3 × 3</text>
  <path d="M90 0h${d}v90H90Z" fill="#148878"/>
  <path d="M0 90h90v${d}H0Z" fill="#4475c4"/>
  <rect x="90" y="90" width="${d}" height="${d}" fill="#ee8c29"/>
  ${['#148878','#4475c4','#ee8c29'].map((color,i)=>`<rect x="140" y="${10+i*39}" width="11" height="11" rx="2" fill="${color}"/>`).join('')}
  <g style="text-anchor:start"><text x="159" y="22">右条 3h = ${num(3*h)}</text><text x="159" y="61">下条 3h = ${num(3*h)}</text><text x="159" y="100">小角 h² = ${num(h*h)}</text></g>
 </g>`,146,`边长增加 h = ${h} cm，面积增加 ${num(6*h+h*h)} cm²。平均变化率为 (3h + 3h + h²)/h = 6 + h = ${num(6+h)} cm²/cm。`];
}
function radialForces(rope){
 const object=rope?`<path d="M29 89H180" stroke="#96a4b7" stroke-width="2"/><circle cx="180" cy="89" r="17" fill="#f9c279" stroke="#ac5b17" stroke-width="2"/>`:
 `<path d="M145 98V82Q145 76 153 75L161 61H199L207 75Q215 76 215 82V98Z" fill="#b7d9ff" stroke="#254976" stroke-width="2"/>
  <path d="M157 76L164 65H196L203 76Z" fill="#fff"/>
  <path d="M154 98v8m52-8v8" stroke="#344866" stroke-width="11"/>`;
 return [`<path d="M47 107H280" stroke="#8aa2bd" stroke-width="2"/>
  <text x="29" y="73">圆心</text><circle cx="29" cy="89" r="4" fill="#233c5d"/>${object}
  <g stroke-width="3" fill="none" stroke-linejoin="round">
   <path d="M180 89V23m-6 9 6-9 6 9" stroke="#2962bf"/>
   <path d="M180 89v66m-6-9 6 9 6-9" stroke="#b34d19"/>
   <path d="M180 89H78m10-6-10 6 10 6" stroke="#087861"/>
  </g><circle cx="180" cy="89" r="3.5" fill="#233c5d"/>
  <text x="233" y="34" fill="#24578f">支持力</text><text x="225" y="151" fill="#a23b0c">重力</text>
  <text x="110" y="71" fill="#086754">${rope?'绳的拉力':'静摩擦力'}</text>`,173,
  rope?'光滑水平桌面上，小球绕固定点匀速转动。桌面没有摩擦，水平细绳的拉力提供向心力。':'汽车在水平弯道上匀速行驶，不打滑，忽略阻力。竖直两力平衡，路面的静摩擦力提供向心力。'];
}
function conceptBoard(t){
 let title,labels,draw,note,question,answer;
 if(subject==='chem'&&t.id==='mole'){
  title='同一张图，换个数法';labels=['数分子','数氧原子'];draw=countOxygen;
  note='先数虚线圈，再猜一猜：去掉圈，哪排的红球更多？';
  question='若两边的氧原子一样多，哪边分子多？';
  answer='例如各有 6 个氧原子，可以组成 3 个 O₂ 分子或 2 个 O₃ 分子。每个分子用得越少，分子就越多。';
 }else if(subject==='math'&&t.id==='chain'){
  title='面积多出来的三块';labels=['h = 1','h = 0.5','h = 0.1'];draw=i=>squareGrowth([1,.5,.1][i]);
  note='原边长 3 cm，图中面积单位是 cm²。把边长的增量 h 调小，猜猜哪一块的面积除以 h 后会趋近于零。';
  question='为什么不能一开始就丢掉小角？';
  answer='当 h 不为 0 时，小角的面积 h² 也算在增量里。除以 h 后它贡献 h，取极限才变成 0。另两条各贡献 3。图画的是增大的一侧，下面的代数推导对负的小增量也成立。';
 }else if(subject==='physics'&&t.id==='centripetal'){
  title='谁提供向心力？';labels=['平路上的车','桌上的绳球'];draw=radialForces;
  note='沿运动方向看横截面。把物体看作一个点，箭头只表示力的方向。换成光滑桌面上的绳球，哪根箭头要改名？';
  question='绳子突然断了，小球往哪里走？';
  answer='若桌面足够大且忽略空气阻力，重力与支持力仍平衡，水平拉力消失。小球沿断绳瞬间的切线做匀速直线运动，不沿半径向外飞。';
 }else return '';
 return `<figure class="concept-board"><figcaption>${title}</figcaption><p>${note}</p>
 <div class="concept-switch" role="group" aria-label="${title}">${labels.map((label,i)=>act('concept',label,'',i,`aria-pressed="${!i}"`)).join('')}</div>
 <div aria-live="polite">${labels.map((label,i)=>{
  const [svg,height,caption]=draw(i);
  return `<div class="concept-frame" ${i?'hidden':''}><svg viewBox="0 0 306 ${height}" role="img" aria-label="${label}：${caption}">${svg}</svg><p>${caption}</p></div>`;
 }).join('')}</div>
 <details><summary>${question}${icons('ChevronDown',16)}</summary><p>${answer}</p></details></figure>`;
}
function answerGuide(q){
 if(!hasGuide(T[q.tid]))return '';
 const retell=q.retell?`<div class="retell"><strong>换个条件，自己讲一遍</strong><p>${hlText(q.retell)}</p><details><summary>讲完再核对 ${icons('ChevronDown',15)}</summary>${hlText(q.check)}</details></div>`:'';
 return `${q.id==='gravity-1'?supportSketch():''}${retell}<details class="law-review"><summary>回看原理 · ${esc(T[q.tid].name)} ${icons('ChevronDown',15)}</summary>${formulaGuide(T[q.tid],true)}</details>`;
}

let toastTimer=0;
function toast(msg){let e=$('#toast');e.textContent=msg;e.classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>e.classList.remove('show'),2600)}

function initial(){return {version:1,goal:5,last:'',study:{},answers:{},days:{},favorites:[],notes:[],samples:[],labLog:{},daily:null,session:null,drafts:[],byBook:false,noMotion:!!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches}}

const diagName='起点自测';
function diagnosticDialog(){
 showDialog('找到适合你的起点',`<div class="reader"><p>从必修和选择性必修${spec.scope}中各抽取两道代表题，共 ${entryTest.length} 题。约需 15 分钟，可以中途离开并从首页继续。</p>
 <p>像平时练习一样，每题提交后都能查看解析。第一次作答尽量不看提示，完成后会按册列出需要回看的课程。小样本只用于选择学习起点，不能预测考试分数。</p>
 <div class="formrow">${link('lesson/'+spec.first,'从第一课开始','textbtn')}${act('rundiag',(state.session?.title===diagName&&!state.session.finished)||state.drafts.some(s=>s.title===diagName)?'继续自测':'开始 '+entryTest.length+' 题自测','btn primary')}</div></div>`)
}
function diagnosticPanel(report=state.diagnostic){
 if(!report)return `<section class="panel guide-block"><div class="formrow"><h2>起点自测</h2>${act('diagnostic','自测 '+entryTest.length+' 题 '+icons('ArrowRight',15),'btn dark small')}</div><p>从${spec.scope}主线中各选两道题，根据本次作答情况定位还需要复习的内容。</p></section>`;
 return `<section class="panel diagpanel"><div class="formrow"><div><h2>起点自测 · 分册建议</h2><p>${daystr(report.at)} · 每册各 2 题，只反映这次自测的知识点。</p></div>${act('diagnostic','重新自测','textbtn')}</div>
 <div class="diagtbl">${titles.slice(0,spec.core).map((n,i)=>{
 const keys=entryTest.slice(i*2,i*2+2),miss=keys.filter(id=>!report.items[id]),t=T[Q[miss[0]||keys[1]].tid];
 return `<div><h3>${n} ${badge('',(2-miss.length)+' / 2',miss.length?'warm':'good')}</h3>
 <small>${miss.length?'建议先复习':'抽查题均通过，可继续挑战'}</small>
 ${miss.length?miss.map(id=>link('lesson/'+Q[id].tid,T[Q[id].tid].name+icons('ChevronRight',14),'textbtn')).join(''):act('one',t.name+icons('ChevronRight',14),'textbtn',t.id+'-3')}</div>`
 }).join('')}</div></section>`
}
function recommended(){
 let list=reviewSet(),bad=list.find(q=>isWrong(q)),unfinished=topics.find(t=>!done(t)&&!master(t)),progress=T[state.last];
 let t=bad?T[bad.tid]:progress&&!master(progress)?progress:unfinished;
 if(!t)return `<div class="panel guide-block"><h2>把不同模块串起来</h2><p>主线课程与拓展都已学过。试试跨模块综合训练，回到实验中解释依据。</p>${act('whichcase','练习北京情境题','textbtn')}</div>`;
 let desc=bad?'有待订正的题目，先回顾关键条件，再做一次。':t===progress?'接着上次的内容学习，先独立完成三档练习。':'按照教材顺序，从尚未完成的内容继续。';
 return `<section class="panel guide-block"><div class="formrow"><div><div class="micro">建议下一步 · ${titles[t.b]}</div><h2>${t.name}</h2><p>${desc}</p></div><div class="group">${link('lesson/'+t.id,'查看课程','btn secondary small')}${bad?act('one','重新答题','btn dark small',bad.id):act('lessonquiz','练习三题','btn dark small',t.id)}</div></div></section>`
}
let storeError='',state=initial(),storageBlocked=false;
const record=x=>!!x&&typeof x==='object'&&!Array.isArray(x);
const validTime=x=>Number.isSafeInteger(x)&&x>=0&&x<=9e13;
const validDate=s=>typeof s==='string'&&/^\d{4}-\d{2}-\d{2}$/.test(s);
const known=(map,id)=>typeof id==='string'&&Object.hasOwn(map,id);
function validResource(v){
 if(typeof v!=='string')return false;
 if(v==='general')return true;
 let a=v.split('.');return a.length===2&&(['t','q','l'].includes(a[0]))&&known(a[0]==='t'?T:a[0]==='q'?Q:labs,a[1])
}
function validate(data){
 const required=cond=>{if(!cond)throw Error('档案格式或内容不正确')};
 required(record(data)&&data.version===1&&[3,5,10,15,20].includes(data.goal)&&['study','answers','days','labLog'].every(k=>record(data[k]))&&Array.isArray(data.notes)&&Array.isArray(data.favorites));
 let out=initial();out.goal=data.goal;out.byBook=!!data.byBook;out.noMotion=!!data.noMotion;out.last=known(T,data.last)?data.last:'';
 for(let [id,s] of Object.entries(data.study)){required(known(T,id)&&record(s)&&validTime(s.at));out.study[id]={at:s.at,done:!!s.done}}
 for(let [id,s] of Object.entries(data.answers)){
  required(known(Q,id)&&record(s)&&['n','ok','run','at'].every(k=>validTime(s[k]))&&s.ok<=s.n&&s.run<=s.ok&&validDate(s.due));
  out.answers[id]={n:s.n,ok:s.ok,run:s.run,at:s.at,last:!!s.last,due:s.due,response:String(s.response??'').slice(0,6000)}
  if(typeof s.priorPass==='boolean')out.answers[id].priorPass=s.priorPass;
 }
 for(let [d,s] of Object.entries(data.days)){
  required(validDate(d)&&record(s)&&[s.q,s.t,s.l].every(Array.isArray));
  out.days[d]={q:combine([],s.q.filter(i=>known(Q,i))),t:combine([],s.t.filter(i=>known(T,i))),l:combine([],s.l.filter(i=>known(labs,i)))};
 }
 for(let [id,s] of Object.entries(data.labLog)){required(known(labs,id)&&validTime(s));out.labLog[id]=s}
 required(data.favorites.every(validResource));out.favorites=combine([],data.favorites);
 for(let s of data.notes){
  required(record(s)&&/^[a-z0-9_-]{1,60}$/.test(s.id)&&typeof s.text==='string'&&s.text.length<=8000&&validResource(s.ref)&&validTime(s.at));
  out.notes.push({id:String(s.id),text:s.text,ref:s.ref,at:s.at,issue:!!s.issue,solved:!!s.solved});
 }
 for(const rec of (data.samples||[])){
  required(record(rec)&&validTime(rec.at)&&known(labs,rec.lab)&&typeof rec.id==='string'&&/^d[0-9a-z_-]{1,50}$/.test(rec.id)&&Number.isFinite(rec.u)&&rec.u>=0&&rec.u<=1&&Array.isArray(rec.p));
  const params=labs[rec.lab].params;
  required(params.length===rec.p.length&&rec.p.every((v,j)=>Number.isFinite(v)&&v>=params[j][2]&&v<=params[j][3]&&Math.abs((v-params[j][2])/params[j][4]-Math.round((v-params[j][2])/params[j][4]))<.0001));
  out.samples.push({id:rec.id,lab:rec.lab,at:rec.at,p:rec.p.slice(),u:rec.u})
 }
 if(record(data.diagnostic)&&validTime(data.diagnostic.at)&&record(data.diagnostic.items)&&entryTest.every(id=>typeof data.diagnostic.items[id]==='boolean'))out.diagnostic={at:data.diagnostic.at,items:Object.fromEntries(entryTest.map(k=>[k,data.diagnostic.items[k]]))};

 let d=data.daily;if(record(d)&&validDate(d.date)&&Array.isArray(d.ids)&&d.ids.every(i=>known(Q,i)))out.daily={date:d.date,ids:combine([],d.ids).slice(0,20)};
 if(subject==='physics' && data.coach!==undefined)out.coach=coach.read(data.coach,required);
 out.session=readQuiz(data.session);
 const prev=Array.isArray(data.drafts)?data.drafts.slice():[];
 if(record(data.paused))prev.unshift(data.paused);
 for(const entry of prev){
  const session=readQuiz(entry);
  if(session&&!sameSet(session,out.session)&&!out.drafts.some(other=>sameSet(other,session)))out.drafts.push(session);
 }
 return out
}
function readQuiz(s){
 if(record(s)&&Array.isArray(s.ids)&&s.ids.length&&s.ids.length<=questions.length&&s.ids.every(i=>known(Q,i))&&Number.isInteger(s.at)&&s.at>=0&&s.at<s.ids.length&&record(s.entries)){
  let a={ids:combine([],s.ids),at:s.at,title:String(s.title||'练习').slice(0,80),back:typeof s.back==='string'&&/^(home|map|bank|journal|lesson|lab|labs|tools)(\/[a-z0-9-]+){0,3}$/.test(s.back)?s.back:'bank',finished:!!s.finished,entries:{}};
  for(let id of a.ids){
   let v=s.entries[id];if(!record(v))continue;
   a.entries[id]={sel:Array.isArray(v.sel)?v.sel.filter(i=>Number.isInteger(i)&&i>=0&&i<4):[],text:String(v.text||'').slice(0,6000),hint:!!v.hint,show:!!v.show,grades:Array.isArray(v.grades)?v.grades.filter(i=>Number.isInteger(i)&&i>=0&&i<12):[],judged:!!v.judged,right:!!v.right}
  }
  if(a.at<a.ids.length)return a;
 }
 return null
}
activate(requestedCourse());
function warning(){
 const w=$('#storewarning');w.hidden=!storeError;w.innerHTML=storeError?esc(storeError)+' '+act('prefs','备份与恢复','textbtn'):'';
}
function save(){
 if(!storageBlocked)try{localStorage.setItem(key,JSON.stringify(state));storeError=''}catch{storeError='浏览器无法写入本地存储，本次记录仅在页面打开期间可用。请及时导出备份。'}
 warning()
}
function touch(d,k,id){
 let s=state.days[d]??={q:[],t:[],l:[]};if(!s[k].includes(id))s[k].push(id)
}
const todayWork=()=>state.days[today()]||{q:[],t:[],l:[]};
const done=t=>!!state.study[t.id]?.done;
function legacyPass(t){
 if(!t.firstCheck||state.answers[t.firstCheck])return false;
 const old=state.answers[t.id+'-1'];
 return old?.priorPass??old?.last??false
}
const passed=t=>practiceIds(t).filter(id=>state.answers[id]?.last).length+Number(legacyPass(t));
const master=t=>passed(t)===3;
const isWrong=q=>state.answers[q.id]?.last===false;
const due=q=>state.answers[q.id]?.due<=today();
const reviewSet=()=>questions.filter(q=>due(q)||isWrong(q)).sort((a,b)=>Number(isWrong(b))-Number(isWrong(a))||state.answers[a.id].at-state.answers[b.id].at);
const issues=()=>state.notes.filter(n=>n.issue&&!n.solved);
function stats(){
 let ans=Object.values(state.answers),n=ans.reduce((s,a)=>s+a.n,0),ok=ans.reduce((s,a)=>s+a.ok,0),num=topics.filter(done).length,passedN=topics.filter(master).length;
 let streak=0,k=state.days[today()]?0:1;while(state.days[today(-k-streak)]&&streak<20000)streak++;
 return {num,n,ok,passedN,qs:ans.length,wrong:ans.filter(a=>!a.last).length,rate:n?pct(ok,n)+'%':'—',streak}
}
function saveRecord(q,result,response){
 let a=state.answers[q.id]||{n:0,ok:0,run:0},run=result?a.run+1:0;
 state.answers[q.id]={n:a.n+1,ok:a.ok+Number(result),run,last:result,at:Date.now(),due:today([0,1,3,7,14,30][Math.min(run,5)]),response};
 // 重做已改为选练的题，既不抹去旧版基础档成绩，也不能绕过新辨析题。
 if(T[q.tid].firstCheck&&q.id===q.tid+'-1')state.answers[q.id].priorPass=a.priorPass??!!a.last;
 touch(today(),'q',q.id);save()
}
function star(ref,words=false){
 const f=state.favorites.includes(ref);
 return act('star',icons('Bookmark',words?17:19)+(words?(f?'已收藏':'收藏'):''),(words?'btn secondary small ':'iconbtn ')+'fav '+(f?'filled':''),ref,'title="'+(f?'取消收藏':'收藏')+'" aria-label="'+(f?'取消收藏':'收藏')+'" aria-pressed="'+f+'"')
}
function toggleStar(ref){
 let i=state.favorites.indexOf(ref),is=i===-1;
 if(is)state.favorites.push(ref);else state.favorites.splice(i,1);
 save();
 $$('[data-act="star"]').filter(b=>b.dataset.v===ref).forEach(btn=>{btn.outerHTML=star(ref,btn.classList.contains('btn'))});
 if(route().startsWith('journal/fav'))render(true);
 toast(is?'已存到学习手记':'已取消收藏')
}
function refInfo(ref){
 const [kind,id]=ref.split('.');
 if(kind==='t')return {name:T[id].name,to:'lesson/'+id,tag:'课程'};
 if(kind==='l')return {name:labs[id].name,to:'lab/'+id,tag:'实验'};
 if(kind==='q')return {name:T[Q[id].tid].name+' · '+lev[Q[id].level]+'题',to:'',tag:'题目',id};
 return {name:'独立手记',tag:'手记'}
}
function showDialog(title,html,klass=''){
 const dialog=$('#modal');dialog.className=klass;
 dialog.innerHTML=`<div class="dialoghead"><h2 id="dialogtitle">${title}</h2>${icoBtn('close','X','关闭')}</div><div class="dialogbody">${html}</div>`;
 if(!dialog.open)dialog.showModal();
 dialog.scrollTop=0;
 dialog.querySelector('[autofocus]')?.focus({preventScroll:true})
}
function closeDialog(){if($('#modal').open)$('#modal').close()}
function noteDialog(ref='general',id='',issue=true){
 let note=id?state.notes.find(n=>n.id===id):null;if(note){ref=note.ref;issue=note.issue}
 const info=refInfo(ref);
 showDialog(note?'编辑手记':'记下想法',`<form id="noteform" data-v="${ref}" data-id="${id}">
 <div class="muted refline">${icons('Bookmark',17)} ${esc(info.name)}</div>
 <div class="radiochips"><label><input type="radio" name="notetype" value="issue" ${issue?'checked':''}><span>${icons('CircleHelp',15)} 疑问</span></label><label><input type="radio" name="notetype" value="memo" ${!issue?'checked':''}><span>${icons('PenLine',15)} 笔记</span></label></div>
 <label for="notetext" class="sr">手记内容</label><textarea rows="6" maxlength="8000" id="notetext" required autofocus placeholder="哪一步还没想通？写下自己的推理或下次要试的方法。">${esc(note?.text)}</textarea>
 <div class="formrow bottom"><span class="muted">${icons('Laptop',16)} 仅保存在本机</span><button class="btn primary" type="submit">${icons('Check',17)} 保存手记</button></div></form>`)
}
function saveNote(form){
 let id=form.dataset.id,memo=$('#notetext').value.trim();if(!memo){$('#notetext').focus();return}
 let n=state.notes.find(n=>n.id===id),t=Date.now();
 if(!n){n={id:'n'+t+'-'+Math.round(Math.random()*1e6),ref:form.dataset.v,solved:false};state.notes.unshift(n)}
 n.at=t;n.text=memo;n.issue=form.elements.notetype.value==='issue';if(!n.issue)n.solved=false;
 save();closeDialog();
 if(route().startsWith('journal')){notef=n.issue?n.solved?'solved':'open':'memo';journalTerm='';if(route()!=='journal/notes')go('journal/notes');else render(true)}
 else if($('#linkednotes')&&refInfo(n.ref).name)$('#linkednotes').innerHTML=relatedNotes(n.ref);
 toast(n.issue?'疑问已保存，可在学习手记中跟进':'笔记已保存')
}
function noteRow(n,mini=false){
 let i=refInfo(n.ref),jump=i.id?act('one',esc(i.name),'textbtn',i.id):i.to?link(i.to,esc(i.name),'textbtn'):i.name;
 return `<div class="note-row ${mini?'mini':''}"><div class="formrow"><div class="group">${badge(n.issue?(n.solved?'Check':'CircleHelp'):'PenLine',n.issue?(n.solved?'已解决':'待解决'):'笔记',n.issue?(n.solved?'good':'warm'):'')}<span class="muted smalltext">${daystr(n.at)}</span></div>${icoBtn('editnote','SquarePen','编辑手记',n.id,'',17)}</div><p>${esc(n.text)}</p><div class="formrow">${mini?'':jump}${n.issue?act('solve',icons(n.solved?'Undo2':'Check',15)+(n.solved?'重新打开':'标为已解决'),'textbtn',n.id):''}</div></div>`
}
function relatedNotes(ref){return state.notes.filter(n=>n.ref===ref).sort((a,b)=>b.at-a.at).map(n=>noteRow(n,true)).join('')}
// 学习首页与统一导航
let stopped=()=>{},homeMotion=()=>{},labAction=()=>{},lastView='',syncing=false;
function go(to){navigate(hrefFor(to))}
function menu(start){
 if(start==='think'&&subject==='physics')return coach.menu();
 let idx=({home:0,tools:0,map:1,lesson:1,bank:2,quiz:2,labs:3,lab:3,journal:4})[start]||0;
 let nav=[['home','House','学习首页','首页'],['map','Map','知识地图','课程'],['bank','NotebookPen','题库练习','练习'],['labs',subject==='math'?'ChartLine':'FlaskConical',spec.experiment,subject==='math'?'演示':'实验'],['journal','BookMarked','学习手记','手记']];
 if(subject==='physics'){nav[0]=['think','House','想通一题','陪练'];if(start==='home')idx=-1}
 $('#top').innerHTML=`<div class="wrap bar"><div class="subject-heading">${wordmark()}${act('subjects',spec.name+icons('ChevronDown',14),'switch-subject','','aria-label="切换学科，当前为'+spec.name+'"')}</div><nav aria-label="主导航">${nav.map(([k,i,s,m],n)=>`<a href="${hrefFor(k)}" ${n===idx?'class="current" aria-current="page"':''}>${icons(i,18)}<span class="desktop">${s}</span><span class="mobile">${m}</span></a>`).join('')}</nav>
 <div class="tools">${act('search',icons('Search',18)+'<span>搜索知识点</span><kbd>/</kbd>','searchtrigger','','aria-label="搜索知识点、题目和手记"')}<div class="divider"></div>${act('prefs',smallAvatar(),'avatar','','aria-label="个人设置与数据备份" title="设置与备份"')}</div></div>`;
 $('#foot').innerHTML=`<div class="wrap footerbar"><span>${icons('Laptop',16)} ${storeError?'临时模式':'本机保存'} <b>·</b> 北京${spec.display}</span><div>${act('about','学习指南','textbtn')}${act('prefs','设置与备份','textbtn')}</div></div>`
}
function heartclass(n){return ['pblue','pred','pcyan','pyellow','ppurple','pgreen'][n%6]}
function ring(n,size=92){
 let normalized=Math.max(0,Math.min(100,n));
 return `<div class="ring" style="width:${size}px;height:${size}px"><svg viewBox="0 0 100 100" width="100%" height="100%" aria-hidden="true"><circle cx="50" cy="50" r="42" fill="none" stroke="#eaf0f6" stroke-width="9"/><circle cx="50" cy="50" r="42" fill="none" stroke="${orange}" stroke-width="9" stroke-linecap="round" stroke-dasharray="${normalized*2.63894} 264" transform="rotate(-90 50 50)"/></svg><strong>${normalized}<small>%</small></strong></div>`
}
const bar=(n,d)=>`<div class="meter" role="progressbar" aria-valuenow="${n}" aria-valuemin="0" aria-valuemax="${d}" aria-label="已学 ${n} 课，共 ${d} 课"><i style="width:${pct(n,d)}%"></i></div>`;
function courseCards(byBook){
 return areaNames.map((name,i)=>{
 let a=byBook?bookColors[i]:i,items=topics.filter(t=>byBook?t.b===i:t.area===i),count=items.filter(done).length;
 return link('map/'+(byBook?'book':'part')+'/'+i,`<div class="courseintro"><h3>${byBook?titles[i].replace('选择性必修','选必'):name}</h3><span>${items.length} 个知识点</span></div>${spec.spot(a)}<div class="coursestat">${bar(count,items.length)}<span>${pct(count,items.length)}%</span></div>`,'coursecard '+heartclass(a))
 }).join('')
}
function trackBar(){
 let st=stats(),current=todayWork().q.length;
 return `<aside class="panel progresscard">
 <div class="sectiontitle"><h2>学习进度</h2>${link('journal/progress','详情 '+icons('ChevronRight',16),'subtle')}</div>
 <div class="progresstop">${ring(pct(st.num,topics.length),94)}<div><p>已完成知识点</p><b>${st.num}</b><span> / ${topics.length}</span></div></div>
 <div class="metrictable"><div><strong>${st.qs}</strong><span>已答题</span></div><div><strong>${st.rate}</strong><span>正确率</span></div>${link('journal/errors',`<strong>${st.wrong}</strong><span>待订正</span>`)}</div>
 <div class="goalline"><strong>${icons('Target',18)} 今日目标</strong>${act('prefs',`<b>${current}</b> / ${state.goal} 题 ${icons('PenLine',14)}`,'subtle','','aria-label="调整每日目标"')}</div>
 <div class="goalprogress">${seq(state.goal,i=>`<i class="${i<current?'lit':''}"></i>`)}</div>
 ${act('daily',icons(current>=state.goal?'CheckCheck':'Zap',18)+(current>=state.goal?'已达标，再练一组':'每日一练')+icons('ArrowRight',18),'btn dark wide')}</aside>`
}
function featuredLab(id){
 let lab=labs[id];
 return link('lab/'+id,`<div class="labthumb ${heartclass(lab.area)}">${labImage(lab,.32)}<span>${icons('Play',16)}</span></div><div class="labcaption"><div><h3>${lab.name}</h3><p>${areaNames[lab.area]} <b>·</b> ${lab.params.length} 个可调参数</p></div>${icons('ArrowUpRight',19)}</div>`,'labcard panel')
}
function home(){
 const t=T[state.last],byBook=state.byBook,session=state.session,active=session&&!session.finished&&(session.ids.length>1||pendingQuiz(session));
 return `<div class="wrap page home">
 <section class="hero" aria-labelledby="featuretitle">
  ${spec.art()}
  <div class="heroleft"><div class="heroeye">${badge('Sparkles','趣味探索','eyebadge')}<span>${spec.eye} <i></i> ${spec.chapter}</span></div>
  <h1 id="featuretitle">${spec.featureName}<svg viewBox="0 0 202 18" aria-hidden="true"><path d="M3 13Q92 -1 195 6Q105 6 42 15" fill="none" stroke="#ffb349" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/></svg></h1>
  <p>${spec.question}</p>
  <div class="heroactions">${link('lesson/'+spec.feature,(done(T[spec.feature])?'复习本课 ':'开始学习 ')+icons('ArrowRight',19),'btn primary')}${link('lab/'+spec.demo,icons('CirclePlay',19)+' 动画演示','btn white')}</div></div>
  ${icoBtn('fly',state.noMotion?'Play':'Pause',state.noMotion?'播放动画':'暂停动画','','flycontrol',15)}</section>
 ${t||active||state.drafts.length?`<div class="resume">${active?link('quiz',icons('NotebookPen',17)+'<span>继续练习</span> '+esc(session.title)+' <b>'+Object.values(session.entries).filter(x=>x.judged).length+' / '+session.ids.length+' 题</b>'+icons('ChevronRight',16)):''}${t?link('lesson/'+t.id,icons('BookOpen',17)+'<span>上次学习</span> '+esc(t.name)+icons('ChevronRight',16)):''}${draftsLink()}</div>`:''}
 ${subject==='chem'?cToolStrip():''}
 <div class="homegrid"><section class="courses">
 <div class="sectiontitle"><div class="group"><h2>课程地图</h2><div class="segments">${act('cards','按专题',!byBook?'on':'','part')}${act('cards','按教材',byBook?'on':'','book')}</div></div>${link('map/'+(byBook?'book':'part')+'/all','全部课程 '+icons('ArrowRight',16),'subtle')}</div>
 <div class="coursegrid" id="homecourses">${courseCards(byBook)}</div></section>${trackBar()}</div>
 <section class="favsims"><div class="sectiontitle"><div class="group"><h2>${spec.labName}</h2>${badge('','可调参数','quiet')}</div>${link('labs','全部 '+Object.keys(labs).length+' 个演示 '+icons('ArrowRight',16),'subtle')}</div><div class="labgrid">${spec.picks.map(featuredLab).join('')}</div></section>
 <section class="startpanel"><div>${icons('Route',29)}<div><h3>从第一课开始，循着教材学${spec.name}</h3><p>${spec.core} 册必修与选择性必修课程，另有 ${topics.filter(t=>t.b>=spec.core).length} 节拓展课程。</p></div></div><div class="group">${act('diagnostic',icons('Target',17)+' 起点自测','btn secondary')}${link('map/book/0','打开必修一 '+icons('ArrowRight',17),'btn dark')}</div></section></div>`
}
function setupSky(){animateCovers([subject])}
function pagehead(title,sub,right='',eyebrow=''){return `<div class="pageheading"><div>${eyebrow?`<div class="micro">${eyebrow}</div>`:''}<h1>${title}</h1><p>${sub}</p></div>${right}</div>`}
function searchBox(id,ph,value=''){return `<label class="searchbox">${icons('Search',18)}<input type="search" autocomplete="off" id="${id}" value="${esc(value)}" placeholder="${ph}" aria-label="${ph}"></label>`}
function options(rows,ch){return rows.map(([v,n])=>`<option value="${esc(v)}" ${String(v)===String(ch)?'selected':''}>${esc(n)}</option>`).join('')}
function selectBox(id,aria,rows,v=''){return `<label class="selectbox"><select id="${id}" aria-label="${aria}">${options(rows,v)}</select>${icons('ChevronDown',15)}</label>`}
const simplifyTerm=s=>String(s).normalize('NFKC').toLowerCase().replace(/[\s·]/g,'').replace(/−/g,'-');
const match=(s,q)=>simplifyTerm(s).includes(simplifyTerm(q));
function topicStr(t){return [t.name,areaNames[t.area],t.intro,t.formula,t.body,t.method,chapter(t).name,titles[t.b],t.when,t.symbols,t.reason].join(' ')}
function filterRows(all,mode='book'){return [['all',all],...(mode==='book'?titles:areaNames).map((s,i)=>[String(i),s])]}
let mapQuery='',mapState='',expanded=new Set(),lastMap='';
function catalog(m='book',v='all'){
 const book=m!=='part',mode=book?'book':'part',value=String(v),items=topics.filter(t=>value==='all'||(book?t.b:t.area)===Number(value));
 const sel=titles.map((_,i)=>String(i)).includes(value)?Number(value):-1;
 if(lastMap!==route()){expanded.clear();mapQuery='';mapState='';lastMap=route()}
 let next=items.find(t=>!done(t))||items[0];
 if(!next)return errPage();
 let nav=filterRows(book?'全部教材':'全部专题',mode).map(([id,label])=>{
 let ts=topics.filter(t=>id==='all'||(book?t.b:t.area)==Number(id));
 return link('map/'+mode+'/'+id,`<span>${label}</span><small>${ts.filter(done).length} / ${ts.length}</small>`,value===id?'selected':'')}).join('');
 return `<div class="wrap page">${pagehead('知识地图','从必修一开始，或按专题补上薄弱环节。每节课都配有例题和三档练习。','<div class="group">'+act('diagnostic',icons('Target',17)+' 起点自测','btn secondary')+act('formulas',icons('Sigma',17)+' 公式速查','btn secondary')+'</div>')}
 <div class="split"><aside class="panel sidebar"><div class="segments stretch">${link('map/book/all','按教材',book?'on':'')}${link('map/part/all','按专题',book?'':'on')}</div><div class="sidenav">${nav}</div></aside>
 <div class="widecol"><div class="mapintro ${heartclass(sel<0?0:book?bookColors[sel]:sel)}"><div><h2>${sel===-1?'全部课程':(book?titles:areaNames)[sel]}</h2><p>${sel===-1?chapters.length+' 个章节 · '+topics.length+' 个知识点':(book?bookDesc:areaDescriptions)[sel]+' · '+items.length+' 个知识点'}</p>
 ${link('lesson/'+next.id,(items.every(done)?'再学一遍':items.some(done)?'继续学习':'开始学习')+icons('ArrowRight',16),'btn small dark')}</div>${spec.spot(sel<0?0:book?bookColors[sel]:sel)}</div>
 <div class="filterrow">${searchBox('mapquery','搜索当前目录、概念或公式',mapQuery)}${selectBox('mapstate','学习状态',[['','全部状态'],['new','尚未学完'],['done','已学完'],['pass','已过关'],['star','已收藏']],mapState)}${act('openall','展开全部','textbtn')}</div>
 <div id="chapterlist" data-mode="${mode}" data-value="${value}">${chapterRows(items)}</div></div></div></div>`
}
function mapItems(){
 let {mode,value}=$('#chapterlist').dataset;return topics.filter(t=>value==='all'||(mode==='book'?t.b:t.area)==Number(value))
}
function progressTag(t){
 let tag=master(t)?'已过关':done(t)?'已学完':state.study[t.id]||passed(t)?'学习中':'未开始';
 return badge(master(t)?'BadgeCheck':done(t)?'CircleCheck':'',tag,master(t)||done(t)?'good':tag==='未开始'?'quiet':'warm')
}
function chapterRows(items){
 let f=items.filter(t=>(!mapQuery||match(topicStr(t),mapQuery))&&(!mapState||(mapState==='done'&&done(t))||(mapState==='new'&&!done(t))||(mapState==='pass'&&master(t))||(mapState==='star'&&state.favorites.includes('t.'+t.id))));
 if(!f.length)return blank('BookOpen','没有匹配的课程','试试其他关键词，或切换到全部状态。',act('clearmap','清空筛选','btn secondary small'));
 return [...new Set(f.map(t=>t.ch))].map((id,i)=>{
 let ts=f.filter(t=>t.ch===id),ch=chapter(ts[0]),c=ts.filter(done).length;
 let open=expanded.size?expanded.has(id):i===0||mapQuery||mapState||items.length<=12;
 return `<details class="chapter panel" data-ch="${id}" ${open?'open':''}><summary><div><div class="micro">${titles[ch.b]} · ${chapterName(ts[0])}</div><h3>${ch.name}</h3></div><div class="group"><span class="muted">${c} / ${ts.length} 课</span>${icons('ChevronDown',18)}</div></summary>
 ${ts.map(t=>`<div class="trow">${link('lesson/'+t.id,`<i class="statusdot ${done(t)||master(t)?'isdone':''}">${icons(done(t)||master(t)?'Check':'BookOpen',15)}</i><span>${t.name} ${spec.guided(t)?icons(subject==='math'?'Lightbulb':'FlaskConical',15):''}</span><div class="itemtail">${progressTag(t)}${icons('ChevronRight',16)}</div>`)}${star('t.'+t.id)}</div>`).join('')}${chapterButton(id)}</details>`
 }).join('')
}
function chapterButton(id,compact=false){
 const all=topics.filter(t=>t.ch===id);
 return `<div class="chaptertest ${compact?'compact':''}">${compact?'':`<span>本章 ${all.length} 个知识点，已过关 ${all.filter(master).length} 个</span>`}${act('chapterDialog',icons('ListChecks',17)+' 章节自测','btn small secondary',id)}</div>`
}
function chapterTitle(id,level){return '章节自测 · '+chapters[id-1].name+' · '+(lev[level]||'综合')}
function chapterPending(id,level){
 let title=chapterTitle(id,level);
 return [state.session,...state.drafts].find(s=>s&&s.title===title&&pendingQuiz(s));
}
function chapterDialog(id){
 const all=topics.filter(t=>t.ch===id);
 if(!all.length)return;
 showDialog('章节自测',`<div class="micro">${titles[all[0].b]} · ${chapters[id-1].name}</div>
 <h3>每个知识点一题，共 ${all.length} 题</h3>
 <p>从本章三档练习中选题，提交后可看解析。完成后会列出需要回看的课程和演示。</p>
 ${['综合','基础','提高','挑战'].map((label,i)=>{
 let saved=chapterPending(id,i);
 let desc=saved?'继续上次练习 · 已提交 '+saved.ids.filter(q=>saved.entries[q]?.judged).length+' 题':['优先选错题和没做过的题，再复习做得最早的题','检验基础概念和常用关系','练习应用条件和计算方法','尝试综合分析与迁移'][i];
 return act('chapterQuiz',`${icons(['Shuffle','BookOpen','PenLine','Target'][i],19)}<span><strong>${label}</strong><small>${desc}</small></span>${icons('ArrowRight',17)}`,'draftrow',id+'-'+i)
 }).join('')}`)
}
function chapterSelection(id,level){
 return topics.filter(t=>t.ch===id).map((t,i)=>{
  const core=practiceIds(t);
  if(level)return core[level-1];
  const ids=core.map((k,j)=>core[(i+j)%3]);
  function rank(k){const a=state.answers[k];return !a?1:!a.last?0:2}
  return ids.sort((a,b)=>rank(a)-rank(b)||(state.answers[a]?.at||0)-(state.answers[b]?.at||0))[0]
 })
}
function beginChapter(v){
 const [id,level]=v.split('-').map(Number),pending=chapterPending(id,level);
 startQuiz(pending?.ids||chapterSelection(id,level),chapterTitle(id,level))
}
function chapterFeedback(s){
 if(!s.title.startsWith('章节自测 · '))return '';
 const incorrect=s.ids.filter(id=>s.entries[id]?.judged&&!s.entries[id].right);
 const chapterNo=T[Q[s.ids[0]].tid].ch;
 if(!incorrect.length&&s.ids.some(id=>!s.entries[id]?.judged))return '';
 const next=topics.find(t=>t.ch===chapterNo+1);
 return `<section class="panel chapterreport"><div class="formrow"><h2>${incorrect.length?'建议回看的知识点':'本章自测全对'}</h2>${act('chapterDialog','换一档再练 '+icons('ArrowRight',15),'textbtn',chapterNo)}</div>
 ${incorrect.length?incorrect.map(id=>{
  const t=T[Q[id].tid];
  return `<div class="fixrow"><div><strong>${esc(t.name)}</strong><p>${hlText(Q[id].stem)}</p><p class="stepkey">${hlText(Q[id].why)}</p></div><div class="group">${link('lesson/'+t.id,'回顾课文','textbtn')}${t.lab?link('lab/'+t.lab,icons('CirclePlay',16)+' 相关演示','textbtn'):''}</div></div>`
 }).join(''):`<p>隔天可以再换一档题，检查自己是否还记得公式的适用条件。</p>${next?link('lesson/'+next.id,'下一章 · '+chapter(next).name+icons('ChevronRight',15),'textbtn'):link('journal/progress','回顾全部进度','textbtn')}`}
 </section>`
}
function refreshMap(){expanded.clear();$('#chapterlist').innerHTML=chapterRows(mapItems());$('[data-act="openall"]').textContent=$$('.chapter').every(d=>d.open)?'收起全部':'展开全部'}
// 演示界面与动画时钟
function labImage(lab,u){return `<svg viewBox="0 0 610 290" aria-hidden="true">${lab.run(lab.defaults,u).svg}</svg>`}

let chosenSample='',recallSample=()=>{},saveSample=()=>{};
const sampleDuration=(f,u)=>f.clock==='演示'?num(u*100,1)+'%':num(f.seconds*u,4)+' '+f.clock;
function sampleRow(rec,idx,full=false){
 let l=labs[rec.lab],o=l.run(rec.p,rec.u),p=l.params.map(([n,unit],i)=>n+' '+num(rec.p[i],5)+(unit?' '+unit:'')).join(' · ');
 return `<div class="sampleline"><div><div class="samplehead"><strong>${full?l.name:'第 '+idx+' 组'}</strong><span>${sampleDuration(o,rec.u)} · ${daystr(rec.at)}</span></div><p>${p}</p>
 <div class="samplevalues">${o.values.map(([k,v])=>`<span>${k} <b>${v}</b></span>`).join('')}</div></div>
 ${act('recall',icons('History',15)+' 恢复画面','textbtn',rec.id)}</div>`
}
function sampleLog(lab){
 let list=state.samples.filter(r=>r.lab===lab.id),n=list.length;
 return `<div class="formrow logbar"><strong>${icons('ClipboardList',17)} 实验记录 ${n?'· '+n+' 组':''}</strong>${act('sample',icons('Plus',16)+' 记录此刻数据','btn small secondary')}</div>
 ${n?list.slice(0,3).map((s,i)=>sampleRow(s,n-i)).join('')+link('journal/samples','全部实验记录 '+icons('ArrowRight',15),'textbtn'):'<p class="muted smalltext">调节参数或拖动时间轴，保存一组数据后可以对照观察。</p>'}`
}
function simPart(lab,detail=false){
 return `<section class="experiment panel ${detail?'full':''}" data-sim="${lab.id}">
 <div class="exphead"><div class="group">${icons(subject==='math'?'ChartLine':'FlaskConical',21)}<h2>${lab.name}</h2></div>${detail?star('l.'+lab.id):link('lab/'+lab.id,icons('Maximize2',16)+' 展开','textbtn')}</div>
 <p class="expintro">${lab.prompt}</p>
 <div class="simgrid"><div class="simleft">
 <div class="simstage"><svg viewBox="0 0 610 290" id="playSvg" role="img" aria-label="${lab.name}动态示意图"></svg>
 <div class="simcontrols"><button id="run" type="button" class="run" aria-label="播放" title="播放" data-act="run">${icons('Play',17)}</button><input type="range" id="progress" class="seek" min="0" max="1000" step="1" aria-label="演示进度"><span id="simTime"></span>${act('tempo','1×','tempo','','aria-label="改变播放速度"')}${icoBtn('reset','RotateCcw','恢复默认参数','','',18)}</div></div>
 <div id="readings" class="readings"></div></div>
 <div class="simright">${lab.params.map(([n,unit,min,max,step,v],i)=>`<label class="slider"><span>${n} <strong><output id="lv${i}">${v}</output> ${unit}</strong></span><input class="siminput" type="range" aria-label="${n}" min="${min}" max="${max}" step="${step}" value="${v}"></label>`).join('')}
 <div class="prediction">${icons('Lightbulb',19)}<div><strong>试一试</strong><p>${lab.test}</p><details><summary>查看解释 ${icons('ChevronDown',15)}</summary><p>${lab.answer}</p></details></div></div></div></div>
 <div id="explog">${sampleLog(lab)}</div></section>`
}
function initExperiment(key,autoplay){
 let lab=labs[key],sv=$('#playSvg'),o=$('#readings'),tm=$('#simTime'),run=$('#run'),timeline=$('#progress'),ranges=$$('.siminput');
 let playing=!state.noMotion&&autoplay,id=0,u=playing?0:.28,last=0,speed=1,duration=7200,closed=false,prev=0;
 const fill=t=>t.style.setProperty('--fill',pct(t.value-t.min,t.max-t.min)+'%');
 function redraw(input=false){
  let a=ranges.map((r,i)=>{if(input){$('#lv'+i).textContent=r.value;fill(r)}return Number(r.value)}),f=lab.run(a,u);
  // 极快现象放慢显示。周期性模型的回放时长仍随参数变化。
  let t=f.seconds;
  if(f.clock==='min')t=t*60;if(f.clock==='μs')t=t*.000001;
  let factor=({orbit:.002,magnet:1.5e6,plate:330000,pend:2.3,spring:3,circle:2.2,flux:12,rc:.6,decay:.36})[key]||1.8;
  duration=Math.max(2800,Math.min(16500,t*factor*1000));
  if(f.clock==='演示')duration=key==='gas'?8300:4700;
  tm.textContent=f.clock==='演示'?num(u*100,0)+'%':num(f.seconds*u,f.seconds>=30?1:f.seconds<1?3:2)+' '+f.clock;
  sv.innerHTML=f.svg;
  if(o.childElementCount!==f.values.length)o.innerHTML=f.values.map(([a])=>`<div><small>${a}</small><b></b></div>`).join('');
  f.values.forEach(([,v],i)=>o.children[i].lastElementChild.textContent=v);
  timeline.value=Math.round(u*1000);fill(timeline)
 }
 function button(){run.innerHTML=icons(playing?'Pause':'Play',17);run.title=playing?'暂停':'播放';run.setAttribute('aria-label',run.title)}
 function loop(t){
  if(closed||!playing)return;
  if(!last)last=t;
  if(t-prev>31){
    if(u>=1){if(t-last>750/speed){u=0;last=t}}
    else {u=Math.min(1,u+Math.min(t-last,100)*speed/duration);last=t}
    redraw();prev=t
  }
  id=requestAnimationFrame(loop)
 }
 function setRunning(x){playing=x;cancelAnimationFrame(id);last=0;if(playing){if(u>=1)u=0;id=requestAnimationFrame(loop)}button()}
 labAction=(actName,btn)=>{
  if(actName==='run')setRunning(!playing);
  if(actName==='tempo'){speed=speed===1?.5:speed===.5?2:1;btn.textContent=speed+'×'}
  if(actName==='reset'){setRunning(false);ranges.forEach((r,i)=>r.value=lab.defaults[i]);u=0;speed=1;$('[data-act="tempo"]').textContent='1×';redraw(true)}
 };
 timeline.oninput=()=>{setRunning(false);u=Number(timeline.value)/1000;redraw()};
 ranges.forEach(r=>r.oninput=()=>{if(playing&&u>=1)u=0;redraw(true)});

 saveSample=()=>{
  setRunning(false);
  let p=ranges.map(s=>Number(s.value)),at=Date.now();
  let old=state.samples.find(r=>r.lab===key);
  if(old&&old.u===u&&old.p.every((v,i)=>v===p[i])){toast('这一组已保存，试试改变参数');return}
  state.samples.unshift({id:'d'+at+'-'+Math.round(Math.random()*1e6),lab:key,p,u,at});
  state.labLog[key]=at;touch(today(),'l',key);save();
  $('#explog').innerHTML=sampleLog(lab);toast('数据已保存到实验记录')
 };
 recallSample=rec=>{
  setRunning(false);u=rec.u;rec.p.forEach((v,i)=>ranges[i].value=v);redraw(true);
  $('.experiment').scrollIntoView({block:'start',behavior:'instant'});toast('已恢复当时的参数与画面')
 };
 redraw(true);setRunning(playing);
 if(chosenSample){let target=state.samples.find(x=>x.id===chosenSample&&x.lab===key);chosenSample='';if(target)requestAnimationFrame(()=>{if(!closed)recallSample(target)})}
 stopped=()=>{closed=true;cancelAnimationFrame(id)}
}
function labSection(v='all'){
 let list=Object.values(labs).filter(l=>v==='all'||l.area===Number(v));
 return `<div class="wrap page">${pagehead(spec.labName,'改变一个条件，先预测，再观察。拖动时间轴可以逐帧比较数据。',act('motion',icons(state.noMotion?'Play':'Pause',16)+(state.noMotion?'开启自动播放':'关闭自动播放'),'btn secondary small'))}
 <div class="pills">${[['all','全部演示'],...areaNames.slice(0,subject==='physics'?5:areaNames.length).map((a,i)=>[String(i),a]),['guide',spec.guidedName]].map(([k,s])=>link('labs/'+k,s+(k==='all'?' '+Object.keys(labs).length:''),k===v?'on':'')).join('')}</div>
 ${v==='guide'?`<div class="guide-block panel"><h2>${spec.guidedName}</h2><p>${spec.guideIntro}</p>${link(subject==='math'?'map/book/5':'map/part/5','打开课程目录 '+icons('ArrowRight',16),'textbtn')}</div><div class="guides">${topics.filter(spec.guided).map(t=>link('lesson/'+t.id,`<div class="micro">${titles[t.b]} · ${chapterName(t)}</div><h3>${t.name}</h3><p>${t.intro}</p><span class="textbtn">打开课程 ${icons('ArrowRight',15)}</span>`,'guide panel')).join('')}</div>`:
`<div class="labgrid large">${list.map(l=>featuredLab(l.id)).join('')}</div>`}</div>`
}
function detailLab(id){
 let l=labs[id];if(!known(labs,id))return errPage();let ref='l.'+id,t=T[l.lesson];
 if(!syncing){state.labLog[id]=Date.now();touch(today(),'l',id);save()}
 return `<div class="wrap page focuspage"><div class="crumb">${link('labs',icons('ArrowLeft',16)+' '+spec.labName)} ${icons('ChevronRight',14)} ${link('labs/'+l.area,areaNames[l.area])}<span></span>${act('note',icons('SquarePen',17)+' 记录问题','btn secondary small',ref)}</div>
 ${simPart(l,true)}
 <div class="panel labextra"><div><div class="micro">配套课程 · ${titles[t.b]}</div><h2>${t.name}</h2>${formulaGuide(t)}</div><div class="group">${link('lesson/'+t.id,'阅读讲解 '+icons('BookOpen',17),'btn secondary')}${act('lessonquiz','练习 3 题 '+icons('ArrowRight',16),'btn primary',t.id)}</div></div>
 <div id="linkednotes">${relatedNotes(ref)}</div>
 <div class="sectiontitle otherlab"><h2>相关课程</h2></div><div class="related-list">${topics.filter(a=>a.lab===id&&a!==t).map(a=>link('lesson/'+a.id,esc(a.name)+icons('ArrowUpRight',15),'badge quiet')).join('')||link('map/part/'+l.area,'更多'+areaNames[l.area]+'知识点 '+icons('ArrowRight',16),'textbtn')}</div></div>`
}
function neighbor(t){
 let sib=topics.filter(i=>i.ch===t.ch),c=chapter(t);
 return `<section class="panel neighbor"><div class="micro">${titles[t.b]} · ${chapterName(t)}</div><h3>${c.name}</h3>${bar(sib.filter(done).length,sib.length)}
 ${sib.map((a,i)=>link('lesson/'+a.id,`<span>${done(a)?icons('CircleCheck',16):pad(i+1)}</span>${a.name}`,a===t?'active':'')).join('')}${chapterButton(t.ch,true)}</section>`
}
function lessonPreview(t){
 if(!t.firstCheck)return lessonQs(t).map(q=>qPreview(q,false)).join('');
 const old=t.id+'-1',legacy=legacyPass(t);
 return `${legacy?'<p class="legacy-credit">基础档沿用原题成绩，提交新辨析题后更新。</p>':''}${practiceIds(t).map(id=>qPreview(Q[id],false)).join('')}
 <details class="old-practice"><summary>选练 · 原基础题（不更新过关进度）${icons('ChevronDown',15)}</summary>${qPreview(Q[old],false)}</details>`;
}
function lesson(id){
 if(!known(T,id))return errPage();
 let t=T[id],ref='t.'+id,lab=labs[t.lab],i=topics.indexOf(t),next=topics[i+1],prev=topics[i-1],cr=chapter(t),isDone=done(t);
 if(!syncing){state.last=t.id;state.study[id]={at:Date.now(),done:isDone};touch(today(),'t',id);save()}
 return `<div class="wrap page lessonpage"><div class="crumb">${link('map/book/'+t.b,icons('ArrowLeft',16)+' '+titles[t.b])}${icons('ChevronRight',15)}${esc(cr.name)}<span></span>${star(ref,true)}${act('note',icons('SquarePen',16)+' 记疑问','btn small secondary',ref)}</div>
 <div class="lessonlayout"><article><section class="panel lecture">
 <div class="group">${badge(spec.guided(t)?subject==='math'?'Lightbulb':'FlaskConical':'BookOpen',areaNames[t.area])} ${progressTag(t)}</div>
 <h1>${t.name}</h1><p class="questionprompt">${t.intro}</p>
 ${moleBridge(t)}${conceptBoard(t)}
 ${formulaGuide(t,true)}<div class="chunk"><h2>${icons('Lightbulb',19)} ${spec.guided(t)?subject==='math'?'思路与条件':'原理与操作':'理解概念'}</h2><p>${hlText(t.body)}</p>${subject==='physics'&&id==='gravity'?supportSketch():''}</div>
 <div class="chunk"><h2>${icons(spec.guided(t)?'ChartLine':'DraftingCompass',19)} ${spec.guided(t)?subject==='math'?'建模与论证':'数据处理':'分析方法'}</h2><p>${hlText(t.method)}</p></div>
 <div class="warningbox">${icons('CircleAlert',19)}<p><strong>易错提醒</strong> ${hlText(t.trap)}</p></div></section>
 ${lab?simPart(lab):''}
 <section class="panel lecture example"><h2>${icons('PenLine',21)} 例题拆解</h2><p>${hlText(t.example)}</p><details><summary>展开解题过程 ${icons('ChevronDown',16)}</summary><div class="answertext">${hlText(t.steps)}</div></details></section>
 <section id="testlist" class="panel lecture"><div class="sectiontitle"><h2>当堂练习</h2><span class="subtle">已通过 ${passed(t)} / 3 档</span></div><div class="qpreview">${lessonPreview(t)}</div>
 <div class="formrow">${act('lessonquiz',icons('Play',16)+' 开始三题练习','btn primary',id)}${doneButton(t)}</div></section>
 ${acrossLesson(t)}<div class="formrow neighbors">${prev?link('lesson/'+prev.id,icons('ArrowLeft',16)+' 上一课','textbtn'):'<span></span>'}${next?link('lesson/'+next.id,'下一课 · '+next.name+icons('ArrowRight',16),'textbtn'):link('journal/progress','回顾学习成果 '+icons('ArrowRight',16),'textbtn')}</div></article>
 <aside class="sidecolumn"><div class="sticky">${neighbor(t)}<section class="panel toolsbox">${doneButton(t)}${act('noteside',icons('PenLine',17)+' 写笔记','textbtn',ref)}<div id="linkednotes">${relatedNotes(ref)}</div></section>${subject==='chem'?cToolStrip(true):''}</div></aside></div></div>`
}
function doneButton(t){return act('done',icons(done(t)?'CircleCheck':'Check',16)+(done(t)?'已学完':'标为学完'),done(t)?'btn small completed':'btn small secondary',t.id,`aria-pressed="${done(t)}" title="${done(t)?'恢复为学习中':'记录已学完'}"`)}
// 题库和作答会话
const freshFilter=()=>({b:'',ch:'',tid:'',area:'',level:'',kind:'',which:'all',term:'',page:1});
let filter=freshFilter();
function filtered(){
 const f=filter;
 return questions.filter(q=>{
 let t=T[q.tid];
 return (f.b===''||t.b==f.b)&&(f.area===''||t.area==f.area)&&(!f.ch||f.ch==t.ch)&&(!f.tid||q.tid===f.tid)&&(!f.level||q.level==f.level)&&(!f.kind||f.kind===q.kind)
 &&(f.which==='all'||(f.which==='case'&&q.context)||(f.which==='new'&&!state.answers[q.id])||(f.which==='wrong'&&isWrong(q))||(f.which==='star'&&state.favorites.includes('q.'+q.id)))
 &&(!f.term||match(t.name+' '+q.stem+' '+(q.context||''),f.term))
 })
}
function qPreview(q,meta=true){
 let t=T[q.tid],a=state.answers[q.id];
 return `<div class="qline">${act('one',`<div class="qlabels">${levelChip(q)}<span>${q.kind==='数值'?'填空':q.kind}</span>${q.context?badge('','北京情境','warm'):''}${meta?`<span>${esc(t.name)}</span>`:''}${a?badge(a.last?'Check':'CircleAlert',a.last?'已答对':'待订正',a.last?'good':'warm'):''}</div><p>${hlText(q.stem)}</p>`,'qtext',q.id)}${star('q.'+q.id)}${icoBtn('one','ChevronRight','进入题目',q.id,'goquestion',17)}</div>`
}
function listQs(){
 let row=filtered(),n=row.length,pages=Math.max(1,Math.ceil(n/10));filter.page=Math.min(filter.page,pages);
 let page=filter.page,part=row.slice((page-1)*10,page*10);
 return `<div class="sectiontitle qcount"><h2>匹配 ${n} 道题</h2>${n?act('setquiz',icons('Shuffle',17)+' 随机练习 '+Math.min(10,n)+' 题','btn small dark'):''}</div>
 ${n?`<div>${part.map(q=>qPreview(q)).join('')}</div>${pages>1?`<div class="pages">${act('page',icons('ChevronLeft',17)+' 上一页','btn small secondary',page-1,page===1?'disabled':'')}<span>${page} / ${pages}</span>${act('page','下一页 '+icons('ChevronRight',17),'btn small secondary',page+1,page===pages?'disabled':'')}</div>`:''}`:blank('Search','暂无匹配的题目','调整章节、难度或关键词再试一次。',act('clearfilter','查看全部题目','btn secondary small'))}`
}
function bank(){
 let s=state.session,f=filter,un=reviewSet(),subt=topics.filter(t=>(f.b===''||f.b==t.b)&&(f.area===''||f.area==t.area)&&(!f.ch||t.ch==f.ch));
 let bs=(k,title,rows)=>selectBox('q-'+k,title,[['',title],...rows],f[k]);
 return `<div class="wrap page bankpage">${pagehead('题库练习',questions.length+' 道原创题，包含 '+questions.filter(q=>q.context).length+' 道北京情境综合题。每题附解题过程。',act('daily',icons('Zap',18)+' 每日一练','btn primary'))}
 ${s&&!s.finished||state.drafts.length?`<div class="resume">${s&&!s.finished?link('quiz',icons('Play',16)+'<span>继续上次练习</span> '+esc(s.title)+' · 第 '+(s.at+1)+' 题'+icons('ChevronRight',16)):''}${draftsLink()}</div>`:''}
 <div class="bankgrid"><div><section class="panel filterpanel">
 <div class="sectiontitle"><div class="pills inline">${[['all','全部'],['case','北京情境'],['new','没做过'],['wrong','错题'],['star','收藏']].map(([k,s])=>act('which',s,k===f.which?'on':'',k)).join('')}</div>${act('clearfilter','重置','textbtn')}</div>
 <div class="bankfilters">
 ${bs('b','全部教材',titles.map((s,i)=>[i,s]))}
 ${bs('ch','全部章节',chapters.filter(c=>f.b===''||f.b==c.b).map(c=>[c.id,c.name]))}
 ${bs('tid','全部知识点',subt.map(t=>[t.id,t.name]))}
 ${bs('area','全部专题',areaNames.map((v,i)=>[i,v]))}
 ${bs('level','全部难度',lev.slice(1).map((s,i)=>[i+1,s]))}
 ${bs('kind','全部题型',[['单选','单选题'],['多选','多选题'],['数值','数值填空'],['解答','综合解答'],...(subject==='chem'?[['化学式','化学式填写'],['配平','方程式配平']]:[])])}
 </div>${searchBox('qterm','搜索题干、情境或知识点',f.term)}</section>
 <section id="qresults" class="panel qresults">${listQs()}</section></div>
 <aside class="sidecolumn"><div class="sticky"><section class="panel practiceaside"><div class="sectiontitle"><h2>复习计划</h2>${icons('History',21)}</div><strong class="bigcount">${un.length}<small> 道待复习</small></strong><p>错题优先。答对后，间隔 1、3、7、14、30 天再次练习。</p>${un.length?act('review','开始复习 '+icons('ArrowRight',17),'btn dark wide'):link('journal/progress','查看学习进度 '+icons('ChevronRight',16),'btn secondary wide')}</section>
 <section class="panel practiceaside"><h2>起点自测</h2><p>${spec.scope}各选两道题，做完查看分册复习建议。</p>${act('diagnostic','开始自测 '+icons('ArrowRight',16),'textbtn')}</section>
 <section class="panel practiceaside"><h2>北京情境训练</h2><p>用一道题练习读图、建立模型或解释实验误差。</p>${[...new Set(questions.filter(q=>q.context).map(q=>q.context))].map((name,i)=>act('casequiz',`<span>${pad(i+1)} · ${name.split(' · ')[1]}</span>${icons('ChevronRight',15)}`,'caselink',name)).join('')}</section></div></aside></div></div>`
}
// 暂存中的每组题保留各题输入、步骤自评、提交结果和当前题号。
function sameSet(a,b){return !!(a&&b)&&a.title===b.title&&a.ids.join('|')===b.ids.join('|')}
function pendingQuiz(s){
 if(!s)return false;
 const keys=s.ids,answered=keys.filter(id=>s.entries[id]?.judged).length;
 const text=keys.some(id=>{let e=s.entries[id];return e&&!e.judged&&(e.text||e.sel?.length||e.show)});
 return !!text||(!s.finished&&keys.length>1&&answered<keys.length&&(answered>0||s.at>0))||
 (s.finished&&answered>0&&answered<keys.length)||(!s.finished&&answered===keys.length&&s.title===diagName)
}
function parkQuiz(s,archive=state.drafts){
 if(!pendingQuiz(s)||archive.some(a=>sameSet(a,s)))return;
 archive.unshift(s)
}
function resumeSaved(i){
 const s=state.drafts[i];if(!s)return;
 state.drafts.splice(i,1);
 parkQuiz(state.session);
 state.session=s;
 if(s.finished){
  const k=s.ids.findIndex(id=>!s.entries[id]?.judged);
  if(k>=0)s.at=k;
 }
 s.finished=false;save();go('quiz')
}
function showDrafts(){
 showDialog('暂存的练习',`<p class="muted smalltext">选择一组继续。已交卷的题目保留原有结果，不重复计分。</p>
 ${state.drafts.map((s,i)=>{
  const n=s.ids.filter(id=>s.entries[id]?.judged).length;
  return act('openSaved',`${icons('NotebookPen',18)}<span><strong>${esc(s.title)}</strong><small>已提交 ${n} / ${s.ids.length} 题 · ${T[Q[s.ids[s.at]].tid].name}</small></span>${icons('ChevronRight',16)}`,'draftrow',i)
 }).join('')}`)
}
function draftsLink(){return state.drafts.length?act('drafts',icons('History',16)+'暂存练习 · '+state.drafts.length+' 组','textbtn saved-link'):''}
function startQuiz(ids,title,back){
 let valid=combine([],ids.filter(id=>known(Q,id)));if(!valid.length){toast('这个范围还没有可练习的题目');return}
 let current=route(),s=state.session,where=back||(current==='quiz'?s?.back:current)||'bank';
 const target={ids:valid,title};
 if(s&&!s.finished&&sameSet(s,target)){go('quiz');return}
 const idx=state.drafts.findIndex(item=>sameSet(item,target));
 if(idx>=0){resumeSaved(idx);return}
 if(!sameSet(s,target))parkQuiz(s);
 else if(s.finished&&pendingQuiz(s)){
  s.at=Math.max(0,s.ids.findIndex(id=>!s.entries[id]?.judged));s.finished=false;save();go('quiz');return
 }
 state.session={ids:valid,at:0,title,back:where,entries:{},finished:false};
 save();go('quiz')
}
function daily(){
 let d=today(),n=state.goal,active=state.session;
 if(active?.title==='每日一练'&&!active.finished&&state.daily?.date===d&&active.ids.every(id=>state.daily.ids.includes(id))){go('quiz');return}
 let visited=todayWork().q,old=state.daily,doneToday=visited.length>=n;
 if(!doneToday&&old?.date===d&&old.ids.length===n&&old.ids.some(i=>!visited.includes(i))){
  let ids=old.ids.filter(i=>!visited.includes(i));startQuiz(ids,'每日一练');return
 }
 let learned=topics.filter(t=>state.study[t.id]||passed(t)).sort((a,b)=>(state.study[b.id]?.at??0)-(state.study[a.id]?.at??0));
 let pre=reviewSet().slice(0,Math.max(1,Math.ceil(n/2))),fresh=learned.flatMap(t=>practiceIds(t).map(id=>Q[id])).filter(q=>!state.answers[q.id]),around=questions.filter(q=>!state.answers[q.id]&&q.level===1&&T[q.tid].b<spec.core);
 let all=[...pre,...fresh,...around,...shuffle(questions.filter(q=>!state.answers[q.id])),...shuffle(questions)];
 let ids=combine([],all.filter(q=>!visited.includes(q.id)).map(q=>q.id)).slice(0,doneToday?n:n-visited.length);
 if(!ids.length)ids=shuffle(questions).slice(0,n).map(q=>q.id);
 state.daily={date:d,ids};startQuiz(ids,doneToday?'加练一组':'每日一练')
}
function quizRef(){
 let s=state.session,id=s.ids[s.at],q=Q[id],t=T[q.tid],r=s.entries[id]??={sel:[],text:'',hint:false,show:false,grades:[],judged:false,right:false};
 return {s,id,q,t,r}
}
function parseVal(value){
 if(subject==='math')return mathValue(value);
 let v=value.trim().normalize('NFKC').replace(/−/g,'-').replace(/\s+/g,'').replace(/×10\^([+-]?\d+)$/i,'e$1');
 const valid=p=>/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(p);
 let a=v.split('/');if(a.length>2||a.some(k=>!valid(k)))return NaN;
 let result=Number(a[0])/(a.length===1?1:Number(a[1]));
 return Number.isFinite(result)?result:NaN
}
function rightNumber(q,text){
 let v=parseVal(text);
 if(subject==='chem'&&['个','种','组','根','对','条'].includes(q.unit))return Number.isInteger(v)&&v===q.val;
 return Number.isFinite(v)&&Math.abs(v-q.val)<=(subject==='math'?(Number.isInteger(q.val)?1e-8:0.000051):Math.max(1e-9,Math.abs(q.val)*.005))
}
function quizLayout(){
 if(!state.session)return bank();
 let {s,id,q,t,r}=quizRef(),idx=s.at;
 if(s.finished)return quizResult(s);
 let judged=r.judged,shown=r.show||judged,optionsBlock='',isOpen=q.kind==='解答',ref='q.'+id;
 if(q.opts){
  optionsBlock=`<div class="choices">${q.opts.map((text,i)=>{
  let sel=r.sel.includes(i),ok=q.key.includes(i);
  return act('answer',`<b>${'ABCD'[i]}</b><span>${hlText(text)}</span>${judged&&ok?icons('CircleCheck',21):judged&&sel?icons('CircleX',21):''}`,'opt '+(sel?'sel ':'')+(judged?(ok?'correct':sel?'incorrect':'') :''),i,(judged?'disabled ':'')+'aria-pressed="'+sel+'"')
  }).join('')}</div>`
 }else if(cIsSpecial(q))optionsBlock=cQuestionInput(q,r);
 else if(!isOpen)optionsBlock=`<label for="entry" class="entrylabel">填写数值</label><div class="entrywrap"><input id="entry" inputmode="text" value="${esc(r.text)}" placeholder="可输入小数或分数" maxlength="80" autocomplete="off" ${judged?'disabled':''}><span>${esc(q.unit)}</span></div><p class="muted smalltext">${subject==='math'?'可输入分数、√、π 和算式。非整数用小数时至少保留四位，单位无需填写。':'按上方单位填写。接受科学计数法，例如 1.2e3，允许 0.5% 的相对误差。'}</p>${subject==='math'&&!judged?symbols():''}`;
 else optionsBlock=`<label for="entry" class="entrylabel">你的推导</label><textarea id="entry" maxlength="6000" rows="5" placeholder="写下研究对象、用到的规律、关键步骤和结论。" ${shown?'disabled':''}>${esc(r.text)}</textarea><p class="muted smalltext">这道解答题采用分步自评，请完成推导后再对照参考解答。</p>`;
 let script=isOpen?`<div class="selfgrade"><h4>${judged?'自评记录':'逐项核对你的解答'}</h4>${q.criteria.map((v,k)=>`<label><input type="checkbox" data-grade="${k}" ${r.grades.includes(k)?'checked':''} ${judged?'disabled':''}> ${esc(v)}</label>`).join('')}${judged?'':`<p>全部做到记为答对，其余记入错题本。</p>${act('judge','确认自评','btn primary')}`}</div>`:'';
 let ans=q.opts?('正确答案 '+q.key.map(i=>'ABCD'[i]).join('、')):isOpen?'参考解答':('参考答案 '+(cIsSpecial(q)?cAnswer(q):numberDisplay(q)));
 let callout=shown?`<section id="feedback" class="feedback ${!judged?'self':r.right?'positive':'negative'}" tabindex="-1" aria-live="polite"><div class="answerstatus">${icons(!judged?'ListChecks':r.right?'CircleCheck':'CircleAlert',21)} ${judged?(r.right?(isOpen?'自评通过':'回答正确'):(isOpen?'自评未通过，已记入错题本':'再想一想，已记入错题本')):'对照解答，自评步骤'}</div>
 <h3>${esc(ans)}</h3><div class="explain">${hlText(q.why).replace(/([②③④⑤])/g,'<br>$1')}</div>${answerGuide(q)}${script}</section>`:'';
 let actions=judged?`<div class="formrow submitrow">${link('lesson/'+t.id,icons('BookOpen',16)+' 回顾知识点','textbtn')}${act('nextquiz',(idx===s.ids.length-1?(s.ids.every(i=>s.entries[i]?.judged)?'查看结果':'下一道未答题'):'下一题')+icons('ArrowRight',17),'btn primary')}</div>`:
 !shown?`<div class="formrow submitrow">${act('hint',icons('Lightbulb',17)+(r.hint?'收起提示':'给我提示'),'textbtn')}${act('judge',(isOpen?'对照参考解答':'提交答案')+icons('ArrowRight',17),'btn primary')}</div>`:'';
 return `<div class="wrap page quizpage"><div class="crumb">${link(s.back,icons('ArrowLeft',16)+' 返回')} ${icons('ChevronRight',16)} ${esc(s.title)}<span></span>${star(ref,true)}${act('note',icons('SquarePen',16)+' 记疑问','btn small secondary',ref)}</div>
 <div class="quizlayout"><div><section class="panel taskcard"><div class="qlabels">${levelChip(q)}<span>${isOpen?'解答题 · 自评':q.kind==='数值'?'数值填空':q.kind+'题'}</span>${q.context?badge('',q.context,'warm'):''} <span>${link('lesson/'+t.id,t.name)}</span></div><h1>${hlText(q.stem)}</h1>
 ${moleBridge(t,q)}${graphCard(q.id)}${optionsBlock}
 <div id="qerror" role="alert"></div>
 ${r.hint&&!shown?`<div class="hintbox">${q.hint?`<strong>先想一步</strong><p>${hlText(q.hint)}</p>`:`<strong>想一想这条关系</strong>${formulaGuide(t)}<p>${hlText(t.method)}</p>`}</div>`:''}
 ${callout}${actions}
 </section><div id="linkednotes">${relatedNotes(ref)}</div></div>
 <aside class="panel quizside"><div class="sectiontitle"><h2>答题卡</h2><span class="muted">${Object.values(s.entries).filter(v=>v.judged).length} / ${s.ids.length}</span></div><div class="answergrid">${s.ids.map((k,n)=>{let v=s.entries[k];return act('quizjump',n+1,`bubble ${v?.judged?v.right?'yes':'no':''} ${n===idx?'here':''}`,n,'aria-label="第 '+(n+1)+' 题"')}).join('')}</div>
 <div class="legend"><span>答对</span><span>待订正</span><span>未答</span></div>
 <div class="quizlink">${s.ids.length>1?act('quizjump',icons('ChevronLeft',15)+' 上一题','textbtn',idx-1,idx===0?'disabled':''):'<span></span>'}${idx<s.ids.length-1?act('quizjump','下一题 '+icons('ChevronRight',15),'textbtn',idx+1):''}</div>
 ${act('finishquiz',s.ids.every(i=>s.entries[i]?.judged)?'查看练习结果':'结束本组练习','btn secondary wide small')}
 <p class="muted smalltext">${storeError?'临时模式，请注意备份。':'作答和草稿自动保存在本机。切换题组后可从题库的“暂存练习”继续。'}</p></aside></div></div>`
}
function questionError(str){$('#qerror').textContent=str;$('#entry')?.focus()}
function judge(){
 let {s,id,q,t,r}=quizRef();if(r.judged)return;
 let correct=false,response=r.text;
 if(q.opts){
  if(!r.sel.length)return questionError('请先选择答案。');
  correct=q.key.length===r.sel.length&&q.key.every(i=>r.sel.includes(i));
  response=r.sel.map(i=>'ABCD'[i]).join('、')
 }else if(cIsSpecial(q)){
  let result=cMark(q,r);
  if(result.msg)return questionError(result.msg);
  correct=result.correct;response=result.response;
 }else if(q.kind==='数值'){
  if(!Number.isFinite(parseVal(r.text)))return questionError('请填写有效数值，不用重复输入单位。');
  correct=rightNumber(q,r.text);
 }else{
  if(!r.text.trim())return questionError('请先写下推理过程，或记录目前卡住的步骤。');
  if(!r.show){r.show=true;save();render(true);revealAnswer();return}
  correct=r.grades.length===q.criteria.length
 }
 r.judged=true;r.right=correct;
 saveRecord(q,correct,response);
 render(true);revealAnswer()
}
function revealAnswer(){requestAnimationFrame(()=>{let el=$('#feedback');if(el){el.focus({preventScroll:true});el.scrollIntoView({block:'nearest',behavior:state.noMotion?'instant':'smooth'})}})}
function finishSession(){
 let s=state.session;s.finished=true;
 if(s.title===diagName&&entryTest.every(id=>s.entries[id]?.judged))state.diagnostic={at:Date.now(),items:Object.fromEntries(entryTest.map(id=>[id,s.entries[id].right]))};
 let a=s.ids.map(id=>Q[id]),t=T[a[0].tid];
 if(a.length===3&&a.every(q=>q.tid===t.id&&s.entries[q.id]?.right)&&master(t)){
  state.study[t.id]={at:Date.now(),done:true};state.last=t.id;touch(today(),'t',t.id)
 }
 save();render()
}
function quizResult(s){
 let judged=s.ids.filter(id=>s.entries[id]?.judged),right=judged.filter(id=>s.entries[id].right),wrong=judged.filter(id=>!s.entries[id].right),rest=s.ids.filter(id=>!s.entries[id]?.judged),manual=judged.filter(id=>Q[id].kind==='解答'),same=s.ids.every(id=>Q[id].tid===Q[s.ids[0]].tid),t=T[Q[s.ids[0]].tid],next=topics[topics.indexOf(t)+1];
 return `<div class="wrap page resultpage"><section class="panel results">${ring(pct(right.length,judged.length),122)}<h1>${judged.length===s.ids.length&&right.length===judged.length?'全部答对！':judged.length?'本次练习结果':'本次未作答'}</h1><p>共 ${s.ids.length} 题，答对 ${right.length} 题，待订正 ${wrong.length} 题，未答 ${rest.length} 题。${manual.length?'其中 '+manual.length+' 道解答题由你自评。':''}</p>
 ${same&&master(t)?badge('BadgeCheck',t.name+' · 三档已过关','good'):''}
 <div class="group resultactions">${link(s.back,'返回原页面','btn secondary')}${draftsLink()}${rest.length?act('resumequiz','继续未答题','btn dark'):''}${wrong.length?act('retry','订正错题 '+icons('ArrowRight',16),'btn primary'):same&&next?link('lesson/'+next.id,'下一课 '+icons('ArrowRight',16),'btn primary'):link('bank','前往题库 '+icons('ArrowRight',16),'btn primary')}</div>
 </section>${chapterFeedback(s)}${s.title===diagName&&!rest.length?diagnosticPanel():''}<section class="panel qresults"><h2>逐题回顾</h2>${s.ids.map((id,i)=>act('inspect',`<span class="bubble ${!s.entries[id]?.judged?'':s.entries[id].right?'yes':'no'}">${i+1}</span><span>${hlText(Q[id].stem)}</span>${icons('ChevronRight',17)}`,'reviewrow',i)).join('')}</section></div>`
}
// 手记、历史、搜索及本地档案
let journalTerm='',notef='open',errorsf='wrong';
function progressPanel(){
 let s=stats(),days=Array.from({length:7},(_,i)=>today(i-6)),den=Math.max(...days.map(d=>state.days[d]?.q.length||0),state.goal,1),tally=[['学完课程',s.num+' / '+topics.length,'BookOpen'],['三档过关',s.passedN+' 课','Award'],['累计作答',s.n+' 次','PenLine'],['总正确率',s.rate,'Target']];
 return `<div class="tallies">${tally.map(([n,v,i])=>`<div class="panel"><p>${icons(i,18)} ${n}</p><b>${v}</b></div>`).join('')}</div>
 ${recommended()}<div class="progressgrid"><section class="panel progbox"><div class="sectiontitle"><h2>最近七天</h2>${badge('Flame','连续学习 '+s.streak+' 天','warm')}</div>
 <div class="week">${days.map((d,i)=>{
 let z=state.days[d]?.q.length||0;return `<div><b>${z}</b><span class="weekbar" style="height:${Math.max(2,z/den*128)}px"></span><small>${i===6?'今天':d.slice(5).replace('-','/')}</small></div>`
 }).join('')}</div><p>同一天重复做同一题只计 1 道。连续学习按打开课程、实验或提交作答的日期统计。</p></section>
 <section class="panel progbox"><h2>专题进度</h2>${areaNames.map((name,i)=>{
 let ts=topics.filter(t=>t.area===i),n=ts.filter(done).length;return link('map/part/'+i,`<span>${name}</span>${bar(n,ts.length)}<span>${n} / ${ts.length}</span>`,'progline '+heartclass(i))
 }).join('')}</section></div>
 ${diagnosticPanel()}<div class="guide-block panel"><h2>如何判断学会了</h2><p>读完后标记“已学完”，或在同一组中答对本课三档题。三档过关看基础、提高、挑战三题各自的最近结果。总正确率按全部提交次数计算，含你确认的自评题，重复练习也会计入。</p><p>复习时先不看例题，试着写出公式的适用条件、画图，再解释一道变式题。隔几天能独立完成，才说明记得牢。</p></div>
 <div class="sectiontitle otherlab"><h2>最近学习</h2></div><div class="panel journalitems">${Object.keys(state.study).sort((a,b)=>state.study[b].at-state.study[a].at).map(id=>link('lesson/'+id,`<span>${T[id].name}</span><small>${daystr(state.study[id].at)}</small>${progressTag(T[id])}${icons('ChevronRight',16)}`,'pastrow')).join('')||blank('BookOpen','从第一课开始','读完课程后，在这里回顾学习进度。',link('lesson/'+spec.first,'开始学习','btn primary small'))}</div>`
}
function notebook(tab='errors'){
 let entries=[['errors','错题本',stats().wrong],['notes','疑问与笔记',issues().length],['fav','我的收藏',state.favorites.length],['samples','实验记录',state.samples.length],['history','答题历史',''],['progress','学习进度','']];
 return `<div class="wrap page journal">${pagehead('学习手记','把暂时没弄明白的问题记下来，下次带着它再做一次实验。',act('note',icons('Plus',19)+' 写手记','btn primary','general'))}
 <div class="pills">${entries.map(([k,n,c])=>link('journal/'+k,n+(c?`<span>${c}</span>`:''),tab===k?'on':'')).join('')}</div>
 ${tab==='progress'?progressPanel():`<div class="panel journalcontent"><div class="formrow journalhead">
 ${tab==='notes'?selectBox('notef','笔记类别',[['open','未解决的疑问'],['solved','已解决的疑问'],['memo','笔记'],['all','全部手记']],notef):tab==='errors'?selectBox('errorsf','错题与复习',[['wrong','待订正'],['due','今日待复习'],['solved','已订正']],errorsf):tab==='samples'?'<h2>已保存的实验数据</h2>':tab==='history'?'<h2>每道题的最近一次作答</h2>':'<h2>收藏的课程、题目与实验</h2>'}
 ${searchBox('journalterm','搜索当前列表',journalTerm)}</div>
 <div id="jitems">${journalList(tab)}</div></div>`}</div>`
}
function journalList(tab){
 if(tab==='samples'){
  return state.samples.filter(r=>match(labs[r.lab].name+' '+labs[r.lab].prompt,journalTerm)).map((r,i)=>sampleRow(r,i,true)).join('')||blank('ClipboardList','没有匹配的实验数据','在实验里点“记录此刻数据”，下次就能还原画面。',link('labs','进入实验室','btn secondary small'))
 }
 if(tab==='notes'){
 let items=state.notes.filter(n=>(notef==='all'||(notef==='open'&&n.issue&&!n.solved)||(notef==='solved'&&n.issue&&n.solved)||(notef==='memo'&&!n.issue))&&match(n.text+refInfo(n.ref).name,journalTerm)).sort((a,b)=>b.at-a.at);
 return items.length?items.map(n=>noteRow(n)).join(''):blank('NotebookPen',journalTerm?'没有找到相关手记':'这里暂时没有记录','在课程、习题或实验里点“记疑问”，手记会自动关联出处。',act('note','写一条手记','btn secondary small','general'))
 }
 if(tab==='fav'){
 let items=[...state.favorites].reverse().filter(r=>{let s=refInfo(r);return match(s.name+(s.id?Q[s.id].stem:''),journalTerm)});
 return items.map(r=>{
 let s=refInfo(r);return s.id?qPreview(Q[s.id]):`<div class="favrow">${badge(s.tag==='课程'?'BookOpen':'FlaskConical',s.tag)}${link(s.to,s.name+icons('ArrowUpRight',16))}${star(r)}</div>`
 }).join('')||blank('Bookmark','没有匹配的收藏','喜欢的课程、题目、实验都可以点书签保存在这里。',link('map','浏览课程','btn secondary small'))
 }
 let items=(tab==='errors'&&errorsf==='due'?reviewSet():questions.filter(q=>{let a=state.answers[q.id];return a&&(tab==='history'||(errorsf==='solved'?a.last&&a.ok<a.n:!a.last))}).sort((a,b)=>state.answers[b.id].at-state.answers[a.id].at)).filter(q=>match(q.stem+T[q.tid].name,journalTerm));
 if(!items.length)return blank('CheckCheck',journalTerm?'没有匹配的题目':tab==='history'?'还没有答题记录':errorsf==='solved'?'还没有已订正的题目':'没有待处理的题目','答错的题目会自动收进错题本。重新答对后，可以在“已订正”中查看。',link('bank','去练习','btn secondary small'));
 return `<div class="formrow reviewline"><span>共 ${items.length} 道题</span>${act('journalquiz','练习这些题 '+icons('ArrowRight',16),'btn dark small',items.slice(0,20).map(q=>q.id).join(','))}</div>`+items.map(q=>{
 let a=state.answers[q.id];return `<article class="historyline">${qPreview(q)}
 <div class="historymeta"><span>${daystr(a.at)} · 作答 ${a.n} 次，答对 ${a.ok} 次</span>${q.kind==='解答'?badge('','本人自评','quiet'):''}<span>${a.last?'下次复习 '+a.due:'需要订正'}</span>${act('analysis','查看上次作答与解析','textbtn',q.id)}</div></article>`
 }).join('')
}
function explainHistory(id){
 let a=state.answers[id],q=Q[id],key=q.opts?q.key.map(k=>'ABCD'[k]+' · '+q.opts[k]).join('、'):q.kind==='数值'?numberDisplay(q):cIsSpecial(q)?cAnswer(q):'见分步解答';
 showDialog('上次作答与解析',`<p>${hlText(q.stem)}</p>${graphCard(id)}<div class="hintbox"><strong>你的作答 · ${a.last?'答对':'待订正'}</strong><p class="pre">${esc(a.response)}</p></div><h3>参考答案</h3><p>${esc(key)}</p><p>${hlText(q.why)}</p>${answerGuide(q)}<div class="formrow">${act('note','记个疑问','textbtn','q.'+id)}${act('one','再做一次','btn primary small',id)}</div>`)
}
function searchResults(val){
 let q=val.trim();
 if(!q)return `<h3 class="smalltitle">常用入口</h3><div class="related-list">${spec.keywords.map(t=>act('suggest',t,'chip',t)).join('')}</div><div class="related-list">${act('formulas',icons('Sigma',17)+' 公式速查','textbtn')}${link('labs/guide',spec.guidedName,'textbtn')}${link('journal/notes','回看疑问','textbtn')}</div>`;
 const a=topics.filter(t=>match(topicStr(t),q)).sort((x,y)=>Number(match(y.name,q))-Number(match(x.name,q))),b=Object.values(labs).filter(l=>match(l.name+l.prompt,q)),c=questions.filter(z=>match(z.stem+(z.context||'')+T[z.tid].name,q)),d=state.notes.filter(n=>match(n.text,q));
 let list=(title,arr,fn)=>arr.length?`<h3 class="smalltitle">${title} · ${arr.length}</h3>${arr.slice(0,8).map(fn).join('')}`:'';
 return list('知识点',a,t=>link('lesson/'+t.id,icons('BookOpen',17)+'<span>'+esc(t.name)+'</span><small>'+titles[t.b]+'</small>','findline'))+
 list(spec.labName,b,l=>link('lab/'+l.id,icons(subject==='math'?'ChartLine':'FlaskConical',17)+l.name,'findline'))+
 list('手记',d,n=>act('editnote',icons('PenLine',17)+esc(n.text.slice(0,32)),'findline',n.id))+
 list('题目',c,z=>act('one',levelChip(z)+esc(z.stem),'findline',z.id))+
 (c.length>8?act('searchbank','在题库中查找更多 '+icons('ArrowRight',15),'textbtn',q):'')||blank('Search','没有找到结果','可以缩短关键词，或搜索公式名称。')
}
function searchDialog(){
 showDialog('搜索',`<label class="searchbox largebox">${icons('Search',21)}<input id="globalsearch" type="search" placeholder="搜索知识点、实验、题目或手记" aria-label="搜索" autofocus autocomplete="off"><kbd>Esc</kbd></label><div id="searchresults">${searchResults('')}</div>`,'finder')
}
function formulaList(term){
 return topics.filter(t=>match([t.name,t.formula,titles[t.b],t.symbols,t.when,t.reason].join(' '),term)).map(t=>{
  const row=link('lesson/'+t.id,`<div>${t.name} <small>${titles[t.b]}</small>${math(t)}</div>${icons('ChevronRight',16)}`,'formulaline');
  return hasGuide(t)?`<div class="law-hit">${row}<details class="law-review"><summary>适用条件、符号与依据 ${icons('ChevronDown',15)}</summary><div class="law-when">${hlText(t.when)}</div>${lawNotes(t)}</details></div>`:row;
 }).join('')||blank('Sigma','没有找到公式','试试概念名称或公式中的字母。')
}
function formulas(){showDialog('公式速查',searchBox('formulaquery','搜索课程名或公式符号')+`<div id="formulalist">${formulaList('')}</div>`,'finder');$('#formulaquery').focus()}
function settings(){
 showDialog('个人设置与备份',`<div class="profilebar">${smallAvatar()}<div><h3>我的${spec.name}自习室</h3><span class="muted">${storeError?'临时模式':topics.filter(done).length+' 节已学完 · '+Object.keys(state.answers).length+' 道已答题 · '+state.notes.length+' 条手记'}</span></div></div>
 <div class="prefrow"><strong>每日练习目标</strong>${selectBox('goal','每日练习目标',[3,5,10,15,20].map(n=>[n,n+' 题']),state.goal)}</div>
 <label class="prefrow"><strong>自动播放首页与实验动画</strong><input role="switch" type="checkbox" id="motionpref" ${!state.noMotion?'checked':''}></label>
 <h3 class="preftitle">数据备份</h3>
 ${subject==='physics'?'<p>“想通一题”的作答、提示和家长观察随物理档案备份，不计入题库正确率。试用模式不保存陪练记录。</p>':''}
 <p>进度、收藏、疑问和作答记录保存在当前浏览器。切换设备或浏览器、使用隐私窗口或清理浏览数据时，可能无法读取原记录。请定期导出。</p>
 <div class="group backupactions">${act('backup',icons('Download',17)+' 导出备份','btn dark small')}${act('restore',icons('Upload',17)+' 导入备份','btn secondary small')}</div>
 <p class="muted smalltext">这里导入与导出${spec.name}单科档案。全科备份请回到学科总览，打开“学习档案”。</p>
 <div class="prefrow">${act('about',icons('Info',17)+' 学习指南与课程依据','textbtn')}<span class="muted">学科漫游</span></div>`)
}
function guide(){
 showDialog('学习指南与课程依据',`<div class="reader">${subject==='physics'?'<h3>想通一题 · 跟着学校进度</h3><p>用一道待订正的作业题，或选一个内置情境，两者不叠加。卡住时只看一句提示，想到下一步就停。点“今天到这里”后，隔三个日历日回到陪练记录，内置情境有对应的新题，作业则从手边的练习选一道自己核对。家长可从“家长陪练”试用完整流程，不写入陪练记录。</p><h3>按章节学习</h3>':'<h3>建议从第一册开始</h3>'}<p>先读问题，写下条件和目标。调整演示前先猜结果，记录预测和观察的差异。遮住答案做例题，再完成基础、提高、挑战三档训练。学完一章后，在知识地图展开章节，点击“章节自测”。综合模式会优先抽取错题和未作答的题。</p>
 <h3>不同阶段怎样用</h3><p>${spec.methods}</p>
<h3>标记与复习</h3><p>学完表示阅读课程或三题全对。过关表示三档练习最近一次都答对。疑问和笔记可关联课程、实验或具体题目。每天优先练错题和到期题，分步题需自己对照解答确认。</p>
 <h3>课程范围</h3><p>${spec.scopeNote}各校用书、进度与具体考试要求以当年发布为准。</p><p>全部练习为原创。交互图形与时间可以缩放，判断结论时以题设、读数和推导为准。实际实验需按学校要求操作。</p><p class="muted smalltext">图标使用 Lucide，许可声明随网页内嵌。</p>
${subject==='physics'?link('think','用学校作业想通一题 '+icons('ArrowRight',16),'btn primary small'):link('lesson/'+spec.first,'打开第一课 '+icons('ArrowRight',16),'btn primary small')}</div>`)
}
function backup(){downloadArchive({app:appId,version:1,exportedAt:new Date().toISOString(),data:state},spec.name+'漫游学习备份')}
let incoming=null;
async function restoreFile(file){
 if(!file)return;
 try{
  if(file.size>15000000)throw Error();
  let d=JSON.parse(await file.text());if(d.app!==appId||d.version!==1)throw Error();
  incoming=validate(d.data);
  showDialog('确认合并备份',`<p>备份含 ${Object.keys(incoming.study).length} 条课程记录、${Object.keys(incoming.answers).length} 道题的答题记录和 ${incoming.notes.length} 条手记，以及 ${incoming.samples.length} 组实验数据。</p><p>保留双方已学完的课程和收藏。同一题或同一条手记采用更新的记录，今日目标和播放偏好从备份恢复。${storageBlocked?'原有档案无法读取，确认后将用合并结果恢复本机存储。':''}</p><div class="formrow">${act('prefs','取消','btn secondary small')}${act('merge','确认合并','btn primary small')}</div>`)
 }catch{incoming=null;showDialog('无法导入',`<p>这份文件无法识别为当前学科的备份，现有记录已保留。请使用“导出备份”生成的 JSON 文件。</p>${act('prefs','返回设置','btn secondary small')}`)}
}
function mergeRecords(silent=false){
 let d=incoming;if(!d)return;
 for(let [k,v] of Object.entries(d.study)){let s=state.study[k];state.study[k]={done:v.done||!!s?.done,at:Math.max(v.at,s?.at||0)}}
 for(let [k,v] of Object.entries(d.answers))if(!state.answers[k]||v.at>state.answers[k].at)state.answers[k]=v;
 for(let [k,v] of Object.entries(d.days)){let a=state.days[k]??={q:[],t:[],l:[]};for(let b of ['q','t','l'])a[b]=combine(a[b],v[b])}
 for(let [k,v] of Object.entries(d.labLog))state.labLog[k]=Math.max(v,state.labLog[k]||0);
 for(let n of d.notes){let prev=state.notes.find(s=>s.id===n.id);if(!prev)state.notes.push(n);else if(n.at>prev.at)Object.assign(prev,n)}
 const present=new Set(state.samples.map(r=>r.id));
 for(let rec of d.samples)if(!present.has(rec.id)){state.samples.push(rec);present.add(rec.id)}
 state.samples.sort((a,b)=>b.at-a.at);
 state.favorites=combine(state.favorites,d.favorites);
 if(!state.last||d.last&&state.study[d.last]?.at>state.study[state.last]?.at)state.last=d.last;
 if(!state.session)state.session=d.session;
 for(let quiz of [...d.drafts,d.session])if(quiz&&!sameSet(quiz,state.session))parkQuiz(quiz);
 if(!state.daily)state.daily=d.daily;
 if(subject==='physics'&&d.coach)state.coach=coach.merge(state.coach,d.coach);
 if(d.diagnostic&&(!state.diagnostic||d.diagnostic.at>state.diagnostic.at))state.diagnostic=d.diagnostic;
 state.byBook=d.byBook;state.goal=d.goal;state.noMotion=d.noMotion;
 storageBlocked=false;incoming=null;save();if(silent===true)return;closeDialog();render(true);toast(storeError?'已合并，当前浏览器仍无法持久保存':'备份已合并')
}
// 路由与事件。笔记、输入值和导入数据在插入页面前均经过转义。
function errPage(){return `<div class="wrap page">${blank('Compass','这里暂时没有课程','可以回到知识地图重新选择。',link('map','回到课程','btn primary'))}</div>`}
function render(keep=false,fromHistory=false){
 stopped();stopped=()=>{};labAction=()=>{};closeDialog();
 let cur=route(),[p,k,i]=cur.split('/'),el=$('#main'),y=window.scrollY;
 if(requestedCourse()!==subject){activate(requestedCourse());resetSubjectView()}
 if(fromHistory&&subject==='physics'&&cur==='think')coach.restore(window.history.state);
 document.documentElement.dataset.subject=subject;document.documentElement.dataset.page=p;
 if(cur==='campus'){renderCampus();return}
 const redirect=requestedItem;requestedItem=null;
 if(redirect?.tab==='2')errorsf='due';
 if(redirect?.tab==='3')notef='open';
 if(redirect?.q&&known(Q,redirect.q)){let q=Q[redirect.q];startQuiz([q.id],T[q.tid].name+' · '+lev[q.level]+'题','bank');return}
 document.documentElement.classList.toggle('quietmode',state.noMotion);
 if(cur!==lastView&&p==='journal')journalTerm='';
 if(!p)p='home';if(p==='quiz'&&!state.session)p='bank';
 let views={home,bank,tools:()=>cToolsPage(k),map:()=>catalog(k,i),lesson:()=>lesson(k),labs:()=>labSection(k),lab:()=>detailLab(k),quiz:quizLayout,journal:()=>notebook(k)};
 if(subject==='physics')views.think=coach.page;
 let body=known(views,p)?views[p]():errPage();
 menu(p);warning();el.innerHTML=body;
 if(keep&&el.firstElementChild)el.firstElementChild.style.animation='none';
 document.title=({think:'想通一题',home:'北京'+spec.display,bank:'题库练习',map:'知识地图',lesson:T[k]?.name,lab:labs[k]?.name,labs:spec.labName,journal:'学习手记',tools:'化学工具',quiz:'答题'}[p]||spec.name+'自习室')+' · '+spec.name+'漫游';
 if(p==='think'&&subject==='physics')coach.mount();
 if($('#flyball,#ovalTracker,#chemDrop'))setupSky();
 if($('[data-sim]'))initExperiment($('[data-sim]').dataset.sim,true);
 if(p==='map'&&$('.chapter'))$('[data-act="openall"]').textContent=$$('.chapter').every(d=>d.open)?'收起全部':'展开全部';
 if(!keep)el.focus({preventScroll:true});
 window.scrollTo({top:keep?y:0,behavior:'instant'});lastView=cur
}
function quizJump(idx){
 let s=state.session;if(!s||idx<0||idx>=s.ids.length)return;
 s.finished=false;s.at=idx;save();render()
}
function nextQuiz(){
 let s=state.session;
 let idx=s.at+1;
 if(idx>=s.ids.length)idx=s.ids.findIndex(id=>!s.entries[id]?.judged);
 if(idx<0)return finishSession();
 quizJump(idx)
}
function toggleAnswer(i,btn){
 let {q,r}=quizRef();if(r.judged)return;
 if(q.kind==='单选')r.sel=[i];else if(r.sel.includes(i))r.sel=r.sel.filter(x=>x!==i);else r.sel.push(i);
 $$('.opt').forEach((b,k)=>{b.classList.toggle('sel',r.sel.includes(k));b.setAttribute('aria-pressed',String(r.sel.includes(k)))});
 $('#qerror').textContent='';save()
}
const actions={
 ...coach.actions,
 ...subjectActions,...cActions,symbol:insertSymbol,
 chapterDialog:v=>chapterDialog(Number(v)),chapterQuiz:beginChapter,
 diagnostic:diagnosticDialog,rundiag:()=>startQuiz(entryTest,diagName,'journal/progress'),whichcase:()=>{filter=freshFilter();filter.which='case';go('bank')},
 sample:()=>saveSample(),recall:id=>{let rec=state.samples.find(r=>r.id===id);if(!rec)return;if($('[data-sim]')?.dataset.sim===rec.lab)recallSample(rec);else{chosenSample=id;go('lab/'+rec.lab)}},
 fly:()=>homeMotion(),run:(v,b)=>labAction('run',b),tempo:(v,b)=>labAction('tempo',b),reset:(v,b)=>labAction('reset',b),
 prefs:settings,about:guide,search:searchDialog,formulas,close:closeDialog,backup,restore:()=>$('#upload').click(),merge:mergeRecords,
 suggest:q=>{$('#globalsearch').value=q;$('#searchresults').innerHTML=searchResults(q);$('#globalsearch').focus()},
 searchbank:q=>{filter=freshFilter();filter.term=q;go('bank')},
 cards:v=>{state.byBook=v==='book';save();$('#homecourses').innerHTML=courseCards(state.byBook);$$('[data-act="cards"]').forEach(b=>b.classList.toggle('on',b.dataset.v===v));$('.courses .subtle').href=hrefFor('map/'+v+'/all')},
 star:toggleStar,note:ref=>noteDialog(ref),noteside:ref=>noteDialog(ref,'',false),editnote:id=>noteDialog('general',id),
 solve:(id,b)=>{
 let n=state.notes.find(s=>s.id===id);if(!n)return;n.solved=!n.solved;n.at=Date.now();save();
 if($('#linkednotes'))$('#linkednotes').innerHTML=relatedNotes(n.ref);else render(true);toast(n.solved?'疑问标为已解决':'疑问已重新打开')
 },
 done:v=>{state.study[v]??={at:Date.now(),done:false};let is=state.study[v].done=!state.study[v].done;save();render(true);toast(is?'已学完，进度已更新':'已恢复为学习中')},
 openall:(v,b)=>{let chs=$$('.chapter'),on=!chs.every(d=>d.open);chs.forEach(d=>d.open=on);b.textContent=on?'收起全部':'展开全部'},
 clearmap:()=>{mapQuery='';mapState='';render(true)},
 motion:()=>{state.noMotion=!state.noMotion;save();render(true);toast(state.noMotion?'已关闭动画自动播放':'已开启动画自动播放')},
 daily,
 clearfilter:()=>{filter=freshFilter();render(true)},
 which:v=>{filter.which=v;filter.page=1;render(true)},
 page:v=>{filter.page=Number(v);$('#qresults').innerHTML=listQs();$('#qresults').scrollIntoView({block:'start'})},
 setquiz:()=>startQuiz(shuffle(filtered()).slice(0,10).map(q=>q.id),'专题练习'),
 casequiz:v=>startQuiz(questions.filter(q=>q.context===v).map(q=>q.id),v),
 one:id=>startQuiz([id],T[Q[id].tid].name+' · '+lev[Q[id].level]+'题'),
 concept:(v,b)=>{
  const board=b.closest('.concept-board');
  board.querySelectorAll('button').forEach(btn=>btn.setAttribute('aria-pressed',String(btn===b)));
  board.querySelectorAll('.concept-frame').forEach((frame,i)=>frame.hidden=i!==Number(v));
 },
 lessonquiz:id=>startQuiz(practiceIds(T[id]),T[id].name+' · 当堂练习'),
 review:()=>startQuiz(reviewSet().slice(0,20).map(q=>q.id),'错题与间隔复习'),
 journalquiz:v=>startQuiz(v.split(','),'回顾练习'),
 analysis:explainHistory,
 answer:(v,b)=>toggleAnswer(Number(v),b),hint:()=>{let {r}=quizRef();r.hint=!r.hint;save();render(true);if(r.hint)document.querySelector('.hintbox')?.scrollIntoView({block:'nearest'})},
 judge,nextquiz:nextQuiz,quizjump:v=>quizJump(Number(v)),inspect:v=>quizJump(Number(v)),
 finishquiz:()=>{
  let s=state.session,n=s.ids.filter(i=>!s.entries[i]?.judged).length;
  if(!n)return finishSession();
  showDialog('还有 '+n+' 题未答',`<p>结束后只统计已提交的题目，可以在结果页继续答题。</p><div class="formrow">${act('close','继续作答','btn secondary')}${act('confirmfinish','查看结果','btn dark')}</div>`)
 },
 confirmfinish:()=>finishSession(),
 retry:()=>{let s=state.session;startQuiz(s.ids.filter(i=>s.entries[i]?.judged&&!s.entries[i].right),'错题订正',s.back)},
 resumequiz:()=>{let s=state.session;quizJump(s.ids.findIndex(i=>!s.entries[i]?.judged))},
 drafts:showDrafts,openSaved:v=>resumeSaved(Number(v))
};
document.addEventListener('click',e=>{
 let a=e.target.closest('a[href]');
 if(a instanceof HTMLAnchorElement&&!e.defaultPrevented&&!e.ctrlKey&&!e.metaKey&&!e.shiftKey&&!e.altKey&&!a.hasAttribute('download')&&!a.target&&a.href.startsWith(learnRoot.href)){
  e.preventDefault();navigate(a.pathname+a.hash);return
 }
 let b=e.target.closest('[data-act]');
 if(b&&!b.disabled){let k=b.dataset.act;if(known(actions,k))actions[k](b.dataset.v,b)}
 if(e.target===$('#modal')){let r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)closeDialog()}
});
document.addEventListener('submit',e=>{if(e.target.id==='noteform'){e.preventDefault();saveNote(e.target)}});
document.addEventListener('input',e=>{
 let el=e.target,v=el.value;
 if(subject==='chem')cWire(el);
 switch(el.id){
 case 'mapquery':mapQuery=v;refreshMap();break;
 case 'schoolterm':$('#schoolhits').innerHTML=schoolHits(v);break;
 case 'globalsearch':$('#searchresults').innerHTML=searchResults(v);break;
 case 'formulaquery':$('#formulalist').innerHTML=formulaList(v);break;
 case 'qterm':filter.term=v;filter.page=1;$('#qresults').innerHTML=listQs();break;
 case 'journalterm':journalTerm=v;$('#jitems').innerHTML=journalList(route().split('/')[1]||'errors');break;
 case 'entry':{let {r}=quizRef();if(!r.judged&&!r.show){r.text=v;$('#qerror').textContent='';save()}break}
 }
});
document.addEventListener('change',e=>{
 let el=e.target,v=el.value,k=el.id;
 if(subject==='chem'){
  if(k==='chemhighlight'){cHighlight=v;cRefreshTable()}
  if(k==='weightmode'){cPrecise=v==='ref';$('#massresult').innerHTML=cMassResult()}
  if(k==='chooseeq'){cEquation=v;render(true)}
 }
 if(k==='goal'){state.goal=Number(v);state.daily=null;save();if(route()==='home')$('.progresscard').outerHTML=trackBar()}
 if(k==='motionpref'){
  state.noMotion=!el.checked;save();document.documentElement.classList.toggle('quietmode',state.noMotion);
  if($('#flyball,#ovalTracker,#chemDrop')){stopped();setupSky()}
  if($('[data-sim]')){stopped();initExperiment($('[data-sim]').dataset.sim,true)}
 }
 if(k==='upload'){let file=el.files[0];el.value='';if(route()==='campus')uploadSchool(file);else restoreFile(file)}
 if(k==='schoolmotion'){for(const id of courseIds)within(id,()=>{state.noMotion=!el.checked;save()});stopped();animateCovers(courseIds)}
 if(k==='mapstate'){mapState=v;refreshMap()}
 if(k==='notef'){notef=v;$('#jitems').innerHTML=journalList('notes')}
 if(k==='errorsf'){errorsf=v;$('#jitems').innerHTML=journalList('errors')}
 if(k.startsWith('q-')){
  let field=k.slice(2);filter[field]=v;filter.page=1;
  if(field==='b'||field==='area'){filter.ch='';filter.tid=''}
  if(field==='ch')filter.tid='';
  render(true)
 }
 if(el.hasAttribute('data-grade')){
  let {r}=quizRef(),i=Number(el.dataset.grade);
  if(el.checked)r.grades=combine(r.grades,[i]);else r.grades=r.grades.filter(g=>g!==i);save()
 }
});
document.addEventListener('keydown',e=>{
 let typing=e.target.matches('input,textarea,select,[contenteditable="true"]'),modal=$('#modal').open;
 if(!modal&&((!typing&&e.key==='/')||((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'))){e.preventDefault();if(route()==='campus')schoolSearch();else searchDialog();return}
 if(e.key==='Enter'&&e.target.id==='schoolterm'){e.preventDefault();$('#schoolhits .findline')?.click();return}
 if(e.key==='Enter'&&e.target.id==='globalsearch'){e.preventDefault();$('#searchresults .findline')?.click();return}
 if(!modal&&route()==='quiz'&&state.session&&!state.session.finished){
  if(e.key==='Enter'&&e.target.classList.contains('coeffBox')){e.preventDefault();let inputs=$$('.gradedCoeff input');let next=inputs[inputs.indexOf(e.target)+1];if(next)next.focus();else judge();return}
  if(e.key==='Enter'&&e.target.id==='entry'&&e.target.tagName==='INPUT'){e.preventDefault();judge();return}
  if(!typing&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&/^[a-dA-D1-4]$/.test(e.key))$$('.opt')['1234abcd'.indexOf(e.key.toLowerCase())%4]?.click()
 }
});
window.addEventListener('popstate',()=>render(false,true));
window.addEventListener('pageshow',e=>{if(e.persisted)render(true)});
window.addEventListener('storage',e=>{const other=courseIds.find(id=>subjects[id].key===e.key);
 if(other&&other!==subject){courseCache.delete(other);if(route()==='campus'&&!$('#modal').open)render(true);return}
 if(e.key===key&&e.newValue){try{state=validate(JSON.parse(e.newValue));if(!$('#modal').open&&!document.activeElement.matches('input,textarea')){syncing=true;render(true)}}catch{toast('另一窗口的记录未能加载')}finally{syncing=false}}});
render()
