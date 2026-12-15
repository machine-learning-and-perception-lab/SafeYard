/* Avvio: orologio, stato iniziale del pulsante, elenco dei cantieri.
 * Caricato per ultimo: usa funzioni definite negli altri file.
 */

// ============================================================
// Clock
// ============================================================
function tickClock(){
  $('clock').textContent = new Date().toLocaleTimeString('it-IT');
}
tickClock();
setInterval(tickClock, 1000);

updateRunButton();
loadSites();
