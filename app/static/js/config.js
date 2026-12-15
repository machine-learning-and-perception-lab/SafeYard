/* Classi rilevabili: voci della checklist e colori.
 * Per aggiungere una classe: una voce in DPI_CLASSES, con id e key uguali
 * a quelli prodotti dal backend (app/backend/config.py).
 */

// ============================================================
// CONFIGURAZIONE CLASSI DPI
// ============================================================
const DPI_CLASSES = [
  { id: 1, key: 'casco',  label: 'Casco',  color: '#FFC845' },
  { id: 2, key: 'gilet',  label: 'Gilet',  color: '#FF6B35' },
  { id: 3, key: 'guanti', label: 'Guanti', color: '#4CD976' },
  // Modello dedicato (backend): attivo solo se selezionato.
  { id: 5, key: 'carico_sospeso', label: 'Carichi sospesi', color: '#B57BFF' },
];
const DETECTION_CLASSES = [
  { id: 0, key: 'persona', label: 'Persona', color: '#3FD0C9' },
  { id: 4, key: 'volto', label: 'Volto', color: '#63B3FF' },
  ...DPI_CLASSES,
];
const activeClasses = new Set();
