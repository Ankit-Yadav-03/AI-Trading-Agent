/**
 * watchlist.js — Watchlist management page logic.
 */
function showAlert(msg, type = 'info') {
  const bar = document.getElementById('alert-bar');
  bar.textContent = msg;
  bar.className = 'alert-bar ' + type;
  setTimeout(() => bar.classList.add('hidden'), 5000);
}

async function loadWatchlist() {
  const tbody = document.getElementById('watchlist-body');
  tbody.innerHTML = '<tr><td colspan="4" class="empty-state loading-pulse">Loading…</td></tr>';
  try {
    const res = await fetch('/api/watchlist/');
    const d = await res.json();
    if (d.tickers.length === 0) {
      tbody.innerHTML = '<tr><td colspan="4" class="empty-state muted">No tickers. Add one above.</td></tr>';
      return;
    }
    tbody.innerHTML = d.tickers.map(item => `
      <tr>
        <td><strong>${item.ticker}</strong></td>
        <td class="muted">${item.added_at ? new Date(item.added_at).toLocaleDateString() : '—'}</td>
        <td class="muted">${item.notes || '—'}</td>
        <td><button class="btn btn-danger btn-sm" onclick="removeTicker('${item.ticker}')">Remove</button></td>
      </tr>
    `).join('');
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="4" class="empty-state" style="color:var(--red)">Error: ${e.message}</td></tr>`;
  }
}

async function addTicker() {
  const ticker = document.getElementById('new-ticker').value.trim().toUpperCase();
  const notes = document.getElementById('new-notes').value.trim();
  if (!ticker) { showAlert('Enter a ticker symbol', 'error'); return; }
  try {
    const res = await fetch('/api/watchlist/add', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ticker, notes: notes || null })
    });
    const d = await res.json();
    if (!res.ok) { showAlert(d.detail || 'Failed to add ticker', 'error'); return; }
    showAlert(d.message, 'success');
    document.getElementById('new-ticker').value = '';
    document.getElementById('new-notes').value = '';
    loadWatchlist();
  } catch (e) {
    showAlert('Error: ' + e.message, 'error');
  }
}

async function removeTicker(ticker) {
  if (!confirm(`Remove ${ticker} from watchlist?`)) return;
  try {
    const res = await fetch('/api/watchlist/' + ticker, { method: 'DELETE' });
    const d = await res.json();
    if (!res.ok) { showAlert(d.detail || 'Failed to remove', 'error'); return; }
    showAlert(d.message, 'success');
    loadWatchlist();
  } catch (e) {
    showAlert('Error: ' + e.message, 'error');
  }
}

async function triggerCycle() {
  const btn = event.target;
  btn.disabled = true;
  btn.textContent = '⏳ Running…';
  try {
    const res = await fetch('/api/watchlist/trigger-cycle', { method: 'POST' });
    const d = await res.json();
    if (!res.ok) { showAlert(d.detail || 'Failed to trigger', 'error'); return; }
    showAlert('Analysis cycle started. Results will appear in Theses when complete.', 'success');
  } catch (e) {
    showAlert('Error: ' + e.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = '▶ Run Analysis Now';
  }
}

loadWatchlist();
