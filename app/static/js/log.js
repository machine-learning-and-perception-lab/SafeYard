/* Pannello log delle detection ed export della sessione in JSON.
 */

// ============================================================
// Log panel + export
// ============================================================
function pushLogEntry(detections){
  if (!detections.length) return;
  const empty = logBody.querySelector('.log-empty');
  if (empty) empty.remove();

  const primary = DETECTION_CLASSES.find(c => c.key === detections[0].category_name)
               || DETECTION_CLASSES[0];

  const entry = document.createElement('div');
  const hasWarning = detections.some(detection => detection.wearing_status === 'warning');
  entry.className = hasWarning ? 'log-entry warning' : 'log-entry';
  entry.style.borderLeftColor = hasWarning ? 'var(--danger)' : primary.color;

  const time = new Date().toLocaleTimeString('it-IT');
  const rows = detections.map(d => {
    const cls = DETECTION_CLASSES.find(c => c.key === d.category_name) || primary;
    const isWarning = d.wearing_status === 'warning';
    const detail = isWarning
      ? `ATTENZIONE · ${d.warning || 'DPI non indossato correttamente'}`
      : `bbox ${JSON.stringify(d.bbox)} · ${(d.score*100).toFixed(0)}%`;
    return `<div class="row${isWarning ? ' warning-row' : ''}"><span class="cls" style="color:${isWarning ? 'var(--danger)' : cls.color}">${d.category_name}</span><span>${detail}</span></div>`;
  }).join('');
  entry.innerHTML = `<span class="t">${time} · frame ${detections[0].image_id}</span>${rows}`;
  logBody.prepend(entry);

  while (logBody.children.length > 25) logBody.removeChild(logBody.lastChild);
}

$('exportBtn').addEventListener('click', () => {
  const payload = {
    info: { model: 'YOLOv8-DPI', format: 'coco', exported_at: new Date().toISOString() },
    categories: DETECTION_CLASSES.map(c => ({ id: c.id, name: c.key })),
    annotations: sessionLog
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `dpi-detections-${Date.now()}.json`;
  a.click();
});
