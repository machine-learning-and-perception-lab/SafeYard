/* Checklist degli elementi da rilevare.
 */

// ============================================================
// DPI checklist rendering
// ============================================================
const dpiList = $('dpiList');
DPI_CLASSES.forEach(c => {
  const row = document.createElement('div');
  row.className = 'dpi-item';
  row.style.setProperty('--swatch', c.color);
  row.style.color = c.color;
  row.dataset.key = c.key;
  row.innerHTML = `
    <div class="checkbox"></div>
    <div class="swatch" style="background:${c.color}"></div>
    <div class="name" style="color:var(--text)">${c.label}</div>
    <div class="count" id="count-${c.key}">0</div>
  `;
  row.addEventListener('click', () => {
    if (activeClasses.has(c.key)) activeClasses.delete(c.key);
    else activeClasses.add(c.key);
    row.classList.toggle('active');
    updateRunButton();
  });
  dpiList.appendChild(row);
});
