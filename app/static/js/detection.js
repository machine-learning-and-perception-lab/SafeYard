/* Avvio e arresto del rilevamento: WebSocket /ws/detection, disegno
 * dei frame ricevuti con i relativi bounding box, conteggi e sessione per l'export.
 */

// ============================================================
// Run / stop detection
// ============================================================
function updateRunButton(){
  const ok = sourceReady && activeClasses.size > 0;
  // Da fermo il pulsante segue la prontezza della sorgente/classi; in corso
  // resta sempre cliccabile, altrimenti non si potrebbe mai premere "Ferma
  // rilevamento" (la sorgente resta comunque connessa: stopRunning() non
  // tocca lo stato di connessione, solo il WebSocket di detection).
  runBtn.disabled = running ? false : !ok;
  if (running){
    runHint.textContent = 'Rilevamento in corso — i box vengono aggiornati in tempo reale.';
  } else if (!sourceReady){
    runHint.textContent = 'Seleziona una sorgente e almeno un DPI per iniziare.';
  } else if (activeClasses.size === 0){
    runHint.textContent = 'Seleziona almeno un DPI da rilevare.';
  } else {
    runHint.textContent = 'Pronto. Premi Avvia rilevamento per iniziare.';
  }
}

runBtn.addEventListener('click', () => running ? stopRunning() : startRunning());

function startRunning(){
  if (!sourceReady || activeClasses.size === 0) return;
  running = true;
  runBtn.textContent = 'Ferma rilevamento';
  runBtn.classList.add('stop');
  recTag.style.display = 'flex';
  recDot.style.display = 'inline-block';
  recLabel.textContent = 'Rilevamento attivo';
  resizeCanvas();

  if (mode === 'upload' && selectedVideoPath) {
    startBackendDetection();
  } else if (mode === 'live' && selectedSiteId && selectedDeviceId) {
    startBackendDetection();
  } else {
    runHint.textContent = 'La sorgente non è pronta. Riconnetti il dispositivo.';
    runHint.classList.add('err');
    stopRunning();
    return;
  }
  updateRunButton();
}

function stopRunning(){
  running = false;
  runBtn.textContent = 'Avvia rilevamento';
  runBtn.classList.remove('stop');
  recTag.style.display = 'none';
  recDot.style.display = 'none';
  recLabel.textContent = 'Standby';

  if (rafId){ cancelAnimationFrame(rafId); rafId = null; }
  latestFrameSeq++;   // scarta i frame ancora in decodifica
  if (pendingFrame && pendingFrame.bitmap) pendingFrame.bitmap.close();
  pendingFrame = null;

  if (socket){
    try { socket.close(); } catch(e){}
    socket = null;
  }

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  DPI_CLASSES.forEach(c => { $(`count-${c.key}`).textContent = '0'; });
  updateRunButton();
}

function startBackendDetection(){
  socket = new WebSocket(wsUrl('/ws/detection'));

  socket.onopen = () => {
    runHint.classList.remove('err');
    runHint.textContent = mode === 'live'
      ? 'Connessione al modello in corso...'
      : 'Elaborazione video in corso...';

    const cfg = {
      classes: Array.from(activeClasses),
      tracker: 'bytetrack.yaml',
      conf: 0.25,
      iou: 0.7,
      imgsz: 640,
      include_image: true,
    };

    if (mode === 'live'){
      cfg.source_type = 'camera';
      cfg.source = selectedDeviceId;   // id restituito dal backend del cantiere (indice o /dev/videoN)
      socket.send(JSON.stringify(cfg));
    } else {
      cfg.source_type = 'file';
      cfg.source = selectedVideoPath;
      cfg.frame_stride = 2;
      socket.send(JSON.stringify(cfg));
    }
  };

  socket.onmessage = event => {
    let message;
    try {
      message = JSON.parse(event.data);
    } catch (e) {
      console.warn('[DPI] messaggio non JSON dal backend', e);
      return;
    }
    if (message.type === 'frame') {
      drawBackendFrame(message);
      updateBackendLog(message);
    } else if (message.type === 'started') {
      console.log('[DPI] Backend pronto');
    } else if (message.type === 'completed') {
      stopRunning();
      runHint.textContent = 'Elaborazione completata.';
      runHint.classList.remove('err');
    } else if (message.type === 'error') {
      stopRunning();
      runHint.textContent = `Errore backend: ${message.message}`;
      runHint.classList.add('err');
    }
  };

  socket.onclose = event => {
    console.log('[DPI] WebSocket chiuso', event.code, event.reason);
    if (running) stopRunning();
  };

  socket.onerror = () => {
    runHint.textContent = 'Impossibile collegarsi al WebSocket del backend.';
    runHint.classList.add('err');
    stopRunning();
  };
}

// Immagine e box vengono disegnati INSIEME, nello stesso requestAnimationFrame,
// dallo stesso messaggio e con la stessa trasformazione (cover). Si tiene solo
// l'ultimo frame decodificato: un frame vecchio non sovrascrive mai uno nuovo.
let latestFrameSeq = 0;
let pendingFrame = null;   // { message, bitmap }

function drawBackendFrame(message){
  placeholder.style.display = 'none';
  const seq = ++latestFrameSeq;

  if (!message.image) {
    scheduleFrameDraw({ message, bitmap: null }, seq);
    return;
  }
  const bytes = Uint8Array.from(atob(message.image), c => c.charCodeAt(0));
  createImageBitmap(new Blob([bytes], { type: 'image/jpeg' }))
    .then(bitmap => scheduleFrameDraw({ message, bitmap }, seq))
    .catch(e => console.warn('[DPI] frame non decodificabile', e));
}

function scheduleFrameDraw(frame, seq){
  if (seq !== latestFrameSeq || !running) {   // superato da un frame piu' recente
    if (frame.bitmap) frame.bitmap.close();
    return;
  }
  if (pendingFrame && pendingFrame.bitmap) pendingFrame.bitmap.close();
  pendingFrame = frame;
  if (!rafId) rafId = requestAnimationFrame(renderPendingFrame);
}

function renderPendingFrame(){
  rafId = null;
  const frame = pendingFrame;
  pendingFrame = null;
  if (!frame || !running) { if (frame && frame.bitmap) frame.bitmap.close(); return; }
  const { message, bitmap } = frame;

  // Coordinate dei bbox = risoluzione originale (source_size), anche se
  // l'immagine inviata e' stata rimpicciolita dal backend.
  const [sourceWidth, sourceHeight] = message.source_size
    || (bitmap ? [bitmap.width, bitmap.height] : [canvas.width, canvas.height]);
  if (!sourceWidth || !sourceHeight) return;
  const scale = Math.max(canvas.width / sourceWidth, canvas.height / sourceHeight);
  const offsetX = (canvas.width - sourceWidth * scale) / 2;
  const offsetY = (canvas.height - sourceHeight * scale) / 2;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (bitmap) {
    ctx.drawImage(bitmap, offsetX, offsetY, sourceWidth * scale, sourceHeight * scale);
    bitmap.close();
  }
  drawDetections();

  function drawDetections(){
    (message.detections || []).forEach(detection => {
      const cls = DETECTION_CLASSES.find(item => item.key === detection.class_name);
      if (!cls) return;
      const [x, y, width, height] = detection.bbox;
      const boxX = offsetX + x * scale;
      const boxY = offsetY + y * scale;
      const boxW = width * scale;
      const boxH = height * scale;
      const hasWarning = detection.wearing_status === 'warning';
      const detectionColor = hasWarning ? '#FF4757' : cls.color;
      const label = hasWarning
        ? `ATTENZIONE · ${cls.label.toUpperCase()}`
        : `${cls.label.toUpperCase()} ${(detection.confidence * 100).toFixed(0)}%`;
      drawBracket(boxX, boxY, boxW, boxH, detectionColor);
      drawLabel(boxX, boxY, label, detectionColor);
    });
  }
}

function updateBackendLog(message){
  const detections = message.detections || [];
  const counts = {};
  detections.forEach(detection => {
    counts[detection.class_name] = (counts[detection.class_name] || 0) + 1;
    sessionLog.push({
      image_id: message.frame_id,
      category_name: detection.class_name,
      category_id: detection.class_id,
      bbox: detection.bbox,
      score: detection.confidence,
      track_id: detection.track_id,
      wearing_status: detection.wearing_status || null,
      warning: detection.warning || null,
    });
  });
  DPI_CLASSES.forEach(c => { $(`count-${c.key}`).textContent = counts[c.key] || 0; });

  if (detections.length && performance.now() - lastLogPush > 650) {
    lastLogPush = performance.now();
    pushLogEntry(detections.map(detection => ({
      image_id: message.frame_id,
      category_name: detection.class_name,
      bbox: detection.bbox,
      score: detection.confidence,
      wearing_status: detection.wearing_status,
      warning: detection.warning,
    })));
  }
}
