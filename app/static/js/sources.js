/* Sorgenti: schede Carica video / Sorgente live, upload del video,
 * scelta del cantiere (backends.ini) e del dispositivo (/api/devices).
 */

// ============================================================
// Tabs: upload vs live
// ============================================================
$('tabUpload').addEventListener('click', () => switchMode('upload'));
$('tabLive').addEventListener('click', () => switchMode('live'));

function switchMode(m){
  // Ferma tutto prima di cambiare modalità
  stopRunning();

  mode = m;
  $('tabUpload').classList.toggle('active', m === 'upload');
  $('tabLive').classList.toggle('active', m === 'live');
  $('uploadBlock').style.display = m === 'upload' ? 'block' : 'none';
  $('liveBlock').style.display = m === 'live' ? 'block' : 'none';

  connected = false;
  selectedSiteId = '';
  selectedDeviceId = '';
  siteSelect.value = '';
  deviceSelect.innerHTML = '<option value="">Seleziona prima un cantiere</option>';
  deviceSelect.disabled = true;
  connectBtn.disabled = true;
  refreshBtn.disabled = true;
  deviceRequest++;   // annulla una ricerca dispositivi ancora in corso
  connectBtn.textContent = 'Connetti al dispositivo';
  connectBtn.classList.remove('connected');
  sourceReady = false;
  placeholder.style.display = 'flex';
  sourceTag.textContent = 'NESSUNA SORGENTE';
  connDot.className = 'dot';
  connLabel.textContent = 'Nessuna sorgente';
  updateRunButton();

  // Rilegge i cantieri: un backend ripartito torna disponibile senza ricaricare la pagina
  if (m === 'live') loadSites();
}

// ============================================================
// Upload
// ============================================================
const dropzone = $('dropzone');
const fileInput = $('fileInput');
const fileChip = $('fileChip');

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('drag'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', e => {
  e.preventDefault(); dropzone.classList.remove('drag');
  if (e.dataTransfer.files[0]) loadVideoFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', e => {
  if (e.target.files[0]) loadVideoFile(e.target.files[0]);
});

async function loadVideoFile(file){
  stopRunning();
  sourceReady = false;
  runHint.textContent = 'Caricamento video nel backend...';
  runHint.classList.remove('err');

  const formData = new FormData();
  formData.append('file', file);

  let uploaded;
  try {
    const response = await fetch(apiUrl('/api/upload'), { method: 'POST', body: formData });
    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try { const j = await response.json(); detail = j.detail || j.message || detail; } catch(e){}
      throw new Error(detail);
    }
    uploaded = await response.json();
  } catch (error) {
    runHint.textContent = `Upload fallito: ${error.message}`;
    runHint.classList.add('err');
    return;
  }

  selectedVideoPath = uploaded.source;
  sourceReady = true;

  dropzone.style.display = 'none';
  fileChip.style.display = 'flex';
  fileChip.className = 'file-chip';
  fileChip.innerHTML = `<span>📼 ${file.name}</span>`;
  const clearBtn = document.createElement('button');
  clearBtn.textContent = '✕';
  clearBtn.onclick = (ev) => {
    ev.stopPropagation();
    stopRunning();
    placeholder.style.display = 'flex';
    sourceReady = false;
    dropzone.style.display = 'block';
    fileChip.style.display = 'none';
    fileInput.value = '';
    sourceTag.textContent = 'NESSUNA SORGENTE';
    connDot.className = 'dot';
    connLabel.textContent = 'Nessuna sorgente';
    updateRunButton();
  };
  fileChip.appendChild(clearBtn);

  sourceTag.textContent = `FILE · ${file.name}`;
  connDot.className = 'dot live';
  connLabel.textContent = 'Sorgente: file caricato';
  runHint.textContent = 'Video caricato. Seleziona i DPI e premi Avvia.';
  updateRunButton();
}

// ============================================================
// Sorgente live multi-cantiere
// ============================================================
const siteSelect = $('siteSelect');
const deviceSelect = $('deviceSelect');
const connectBtn = $('connectBtn');
const refreshBtn = $('refreshBtn');

async function loadSites(){
  siteSelect.innerHTML = '<option value="">Caricamento cantieri...</option>';

  // 1) Elenco dei backend (backends.ini) servito dall'HUB. Se manca, si usa solo l'HUB.
  let backends = [];
  let warning = '';
  try {
    backends = await fetchJson(`${HUB}/api/backends`);
  } catch (error) {
    warning = ` Elenco backend non leggibile (${error.message}): uso solo ${HUB}.`;
  }
  if (!backends.length) backends = [{ id: 'locale', name: 'Backend locale', url: HUB }];

  // 2) Ogni backend risponde o no: uno spento non blocca gli altri.
  //    I dispositivi si chiedono solo quando si sceglie il cantiere (vedi loadDevices).
  const results = await Promise.allSettled(backends.map(b => fetchJson(`${b.url}/api/health`)));

  sitesCatalog = {};
  let offline = 0;
  results.forEach((res, i) => {
    const b = backends[i];
    const down = res.status !== 'fulfilled';
    if (down) offline++;
    sitesCatalog[b.id] = { name: b.name || b.url, url: b.url, offline: down };
  });

  const keys = Object.keys(sitesCatalog);
  siteSelect.innerHTML = keys.length
    ? '<option value="">— Seleziona cantiere —</option>' + keys.map(k => {
        const s = sitesCatalog[k];
        return `<option value="${escapeHtml(k)}"${s.offline ? ' disabled' : ''}>${escapeHtml(s.name)}${s.offline ? ' (offline)' : ''}</option>`;
      }).join('')
    : '<option value="">Nessun cantiere configurato</option>';

  const online = keys.length - offline;
  let summary = 'Nessun cantiere configurato.';
  if (keys.length){
    summary = online === 1 ? '1 cantiere disponibile' : `${online} cantieri disponibili`;
    if (offline) summary += offline === 1 ? ', 1 non raggiungibile' : `, ${offline} non raggiungibili`;
    summary += '.';
  }
  $('liveHint').textContent = summary + warning;
}

siteSelect.addEventListener('change', () => {
  selectedSiteId = siteSelect.value;
  selectedDeviceId = '';
  connected = false;
  sourceReady = false;
  connectBtn.textContent = 'Connetti al dispositivo';
  connectBtn.classList.remove('connected');

  if (!selectedSiteId){
    deviceRequest++;   // annulla una ricerca in corso
    deviceSelect.disabled = true;
    deviceSelect.innerHTML = '<option value="">Seleziona prima un cantiere</option>';
    connectBtn.disabled = true;
    refreshBtn.disabled = true;
    updateRunButton();
    return;
  }
  loadDevices();
});

// Chiede al backend del cantiere scelto i dispositivi che riesce ad aprire adesso
// (rilevamento automatico: nessun elenco scritto a mano).
let deviceRequest = 0;   // scarta la risposta di una ricerca superata da una piu' recente
async function loadDevices(){
  const token = ++deviceRequest;
  const site = sitesCatalog[selectedSiteId];
  selectedDeviceId = '';
  deviceSelect.disabled = true;
  deviceSelect.innerHTML = '<option value="">Ricerca dispositivi...</option>';
  connectBtn.disabled = true;
  refreshBtn.disabled = true;
  $('liveHint').textContent = `Ricerca dei dispositivi su ${site.name}...`;
  updateRunButton();

  let data;
  try {
    data = await fetchJson(`${site.url}/api/devices`, 45000);
  } catch (error) {
    if (token !== deviceRequest) return;
    deviceSelect.innerHTML = '<option value="">Backend non raggiungibile</option>';
    refreshBtn.disabled = false;
    $('liveHint').textContent = `Impossibile leggere i dispositivi di ${site.name} (${error.message}).`;
    return;
  }
  if (token !== deviceRequest) return;

  const devices = data.cameras || [];
  deviceSelect.disabled = !devices.length;
  deviceSelect.innerHTML = devices.length
    ? '<option value="">— Seleziona dispositivo —</option>' +
      devices.map(d => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.name)}</option>`).join('')
    : '<option value="">Nessun dispositivo trovato</option>';
  refreshBtn.disabled = false;

  let hint = devices.length
    ? `${devices.length === 1 ? '1 dispositivo disponibile' : `${devices.length} dispositivi disponibili`} su ${site.name}.`
    : `Nessuna webcam trovata su ${site.name}.`;
  if (data.busy) hint += ' Rilevamento in corso su questo backend: elenco dell\'ultima ricerca.';
  $('liveHint').textContent = hint;
  updateRunButton();
}

refreshBtn.addEventListener('click', () => {
  if (!selectedSiteId) return;
  if (connected){
    $('liveHint').textContent = 'Disconnetti il dispositivo prima di aggiornare l\'elenco.';
    return;
  }
  loadDevices();
});

deviceSelect.addEventListener('change', () => {
  selectedDeviceId = deviceSelect.value;
  connected = false;
  sourceReady = false;
  connectBtn.disabled = !selectedDeviceId;
  connectBtn.textContent = 'Connetti al dispositivo';
  connectBtn.classList.remove('connected');

  updateRunButton();
});

connectBtn.addEventListener('click', () => {
  if (connected){
    stopRunning();
    connected = false;
    sourceReady = false;
    connectBtn.textContent = 'Connetti al dispositivo';
    connectBtn.classList.remove('connected');
    sourceTag.textContent = 'NESSUNA SORGENTE';
    connDot.className = 'dot';
    connLabel.textContent = 'Nessuna sorgente';
    updateRunButton();
    return;
  }
  if (!selectedSiteId || !selectedDeviceId) return;

  const opt = deviceSelect.options[deviceSelect.selectedIndex];

  sourceReady = true;
  connected = true;
  connectBtn.textContent = 'Disconnetti';
  connectBtn.classList.add('connected');
  sourceTag.textContent = `Live · ${sitesCatalog[selectedSiteId].name} / ${opt.textContent}`;
  connDot.className = 'dot live';
  connLabel.textContent = `Device: ${opt.textContent}`;
  updateRunButton();
});
