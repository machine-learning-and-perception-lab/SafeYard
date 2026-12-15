/* Canvas: dimensionamento e primitive di disegno (bracket, etichette).
 */

// ============================================================
// Canvas sizing
// ============================================================
function resizeCanvas(){
  const rect = $('viewerInner').getBoundingClientRect();
  canvas.width = rect.width;
  canvas.height = rect.height;
}
window.addEventListener('resize', resizeCanvas);

// ============================================================
// Drawing helpers
// ============================================================
function drawBracket(x,y,w,h,color){
  const len = Math.max(8, Math.min(w,h) * 0.24);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.4;
  ctx.lineJoin = 'round';
  const corners = [
    [[x,y+len],[x,y],[x+len,y]],
    [[x+w-len,y],[x+w,y],[x+w,y+len]],
    [[x+w,y+h-len],[x+w,y+h],[x+w-len,y+h]],
    [[x+len,y+h],[x,y+h],[x,y+h-len]],
  ];
  corners.forEach(pts => {
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    ctx.lineTo(pts[1][0], pts[1][1]);
    ctx.lineTo(pts[2][0], pts[2][1]);
    ctx.stroke();
  });
  ctx.fillStyle = color + '14';
  ctx.fillRect(x,y,w,h);
}

function drawLabel(x,y,text,color){
  ctx.font = '600 11px "IBM Plex Mono", monospace';
  const padX = 6, textW = ctx.measureText(text).width;
  const boxW = textW + padX*2, boxH = 18;
  const by = Math.max(0, y - boxH - 2);
  ctx.fillStyle = color;
  ctx.fillRect(x, by, boxW, boxH);
  ctx.fillStyle = '#0A0D12';
  ctx.fillText(text, x + padX, by + 13);
}
