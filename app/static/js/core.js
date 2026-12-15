/* Stato della sessione, indirizzi dei backend (HUB e cantiere attivo),
 * helper HTTP e riferimenti agli elementi della pagina.
 */

// ============================================================
// STATE
// ============================================================
let mode = 'upload';           // 'upload' | 'live'
let sourceReady = false;
let running = false;
let sessionLog = [];
let frameCounter = 0;
let lastLogPush = 0;
let rafId = null;
let socket = null;
let selectedVideoPath = '';
let selectedSiteId = '';
let selectedDeviceId = '';
let sitesCatalog = {};
let connected = false;

const backendFromQuery = new URLSearchParams(location.search).get('backend');
const defaultBackend = location.origin.startsWith('http') ? location.origin : 'http://127.0.0.1:8000';
// HUB = backend da cui e' stata aperta la dashboard (o ?backend=...): fornisce
// l'elenco dei cantieri (backends.ini) e riceve i video caricati.
// Ogni cantiere ha pero' il proprio backend: vedi activeBackend().
const HUB = (backendFromQuery || defaultBackend).replace(/\/$/, '');

// Backend da usare ora: in modalita' live quello del cantiere scelto,
// altrimenti l'HUB. La chiave del catalogo e' l'id della sezione in backends.ini.
function activeBackend(){
  const site = mode === 'live' ? sitesCatalog[selectedSiteId] : null;
  return site ? site.url : HUB;
}
const apiUrl = (path) => `${activeBackend()}${path}`;
const wsUrl = (path) => activeBackend().replace(/^http/, 'ws') + path;

function fetchJson(url, timeoutMs = 4000){
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  return fetch(url, { signal: controller.signal })
    .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
    .catch(e => { throw e.name === 'AbortError' ? new Error('timeout') : e; })
    .finally(() => clearTimeout(timer));
}

const escapeHtml = (s) => String(s).replace(/[&<>"']/g,
  c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// ============================================================
// DOM refs
// ============================================================
const $ = (id) => document.getElementById(id);
const canvas = $('overlayCanvas');
const ctx = canvas.getContext('2d');
const placeholder = $('placeholder');
const sourceTag = $('sourceTag');
const recTag = $('recTag');
const connDot = $('connDot');
const connLabel = $('connLabel');
const recDot = $('recDot');
const recLabel = $('recLabel');
const runBtn = $('runBtn');
const runHint = $('runHint');
const logBody = $('logBody');
