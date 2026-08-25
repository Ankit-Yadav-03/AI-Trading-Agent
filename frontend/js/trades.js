/**
 * trades.js — Trades page logic.
 */
let _currentTab = 'open';

// ── Currency formatter — market-aware ────────────────────────────────────
const _market = window.__MARKET__ || 'india';
const _currency = _market === 'us' ? 'USD' : 'INR';
const _locale   = _market === 'us' ? 'en-US' : 'en-IN';

const fmt = {
  money: (v) => v == null ? '—' : new Intl.NumberFormat(_locale, {
    style: 'currency', currency: _currency,
    minimumFractionDigits: 2, maximumFractionDigits: 2
  }).format(parseFloat(v)),
  pct:  (v) => v == null ? '—' : (parseFloat(v) >= 0 ? '+' : '') + parseFloat(v).toFixed(2) + '%',
  date: (s) => s ? new Date(s).toLocaleString() : '—',
};

function showAlert(msg, type = 'info') {
  const bar = document.getElementById('alert-bar');
  bar.textContent = msg;
  bar.className = 'alert-bar ' + type;
  setTimeout(() => bar.classList.add('hidden'), 5000);
}

function switchTab(tab) {
  _currentTab = tab;
  document.querySelectorAll('.tab').forEach((t, i) => t.classList.toggle('active', i === (tab === 'open' ? 0 : 1)));
  document.getElementById('tab-open').classList.toggle('hidden', tab !== 'open');
  document.getElementById('tab-closed').classList.toggle('hidden', tab !== 'closed');
  if (tab === 'open') loadOpen();
  else loadClosed();
}

async function loadOpen() {
  const container = document.getElementById('open-trades-list');
  container.innerHTML = '<div class="empty-state loading-pulse">Loading…</div>';
  try {
    const res = await fetch('/api/trades/open');
    const d = await res.json();
    if (d.trades.length === 0) {
      container.innerHTML = '<div class="empty-state muted">No open trades. Approve a thesis to open a position.</div>';
      return;
    }
    container.innerHTML = d.trades.map(t => renderTradeCard(t, true)).join('');
  } catch (e) {
    container.innerHTML = '<div class="empty-state" style="color:var(--red)">Error: ' + e.message + '</div>';
  }
}

async function loadClosed() {
  const container = document.getElementById('closed-trades-list');
  container.innerHTML = '<div class="empty-state loading-pulse">Loading…</div>';
  const outcome = document.getElementById('filter-outcome').value;
  const ticker = document.getElementById('filter-ticker').value.trim().toUpperCase();
  let url = '/api/trades/history?limit=100';
  if (outcome) url += '&outcome=' + outcome;
  if (ticker) url += '&ticker=' + ticker;
  try {
    const res = await fetch(url);
    const d = await res.json();
    if (d.trades.length === 0) {
      container.innerHTML = '<div class="empty-state muted">No closed trades found.</div>';
      return;
    }
    container.innerHTML = d.trades.map(t => renderTradeCard(t, false)).join('');
  } catch (e) {
    container.innerHTML = '<div class="empty-state" style="color:var(--red)">Error: ' + e.message + '</div>';
  }
}

function renderTradeCard(t, isOpen) {
  const pnlVal = isOpen ? null : (t.net_pnl || 0);
  const pnlClass = pnlVal == null ? '' : (pnlVal >= 0 ? 'pos' : 'neg');
  return `<div class="trade-card">
    <div class="trade-header">
      <span class="trade-ticker">${t.ticker}</span>
      <span class="badge badge-${t.direction}">${t.direction}</span>
      <span class="badge badge-${t.status}">${t.status}</span>
      <span class="muted" style="font-size:12px;margin-left:auto">${t.market?.toUpperCase() || ''}</span>
      ${isOpen ? `<button class="btn btn-danger btn-sm" onclick="closePosition('${t.id}', '${t.ticker}')">Close Position</button>` : ''}
    </div>
    <div class="trade-meta">
      <span>Entry: <strong>${fmt.money(t.entry_price)}</strong></span>
      ${t.exit_price ? `<span>Exit: <strong>${fmt.money(t.exit_price)}</strong></span>` : ''}
      <span>Shares: <strong>${t.shares}</strong></span>
      <span>Cost: ${fmt.money(t.transaction_cost_total)}</span>
      ${t.holding_days != null ? `<span>Held: ${t.holding_days}d</span>` : ''}
      ${t.close_reason ? `<span>Reason: ${t.close_reason}</span>` : ''}
      ${!isOpen ? `<span class="${pnlClass}">Net P&L: <strong>${fmt.money(t.net_pnl)}</strong></span>` : ''}
      <span class="muted">${fmt.date(t.opened_at)}</span>
      ${t.review_completed ? '<span class="muted">✓ Reviewed</span>' : ''}
    </div>
  </div>`;
}

async function closePosition(id, ticker) {
  if (!confirm(`Close ${ticker} position? This places a live order.`)) return;
  try {
    const res = await fetch('/api/trades/' + id + '/close', { method: 'POST' });
    const d = await res.json();
    if (!res.ok) { showAlert(d.detail || 'Close failed', 'error'); return; }
    showAlert(d.message, 'success');
    loadOpen();
  } catch (e) {
    showAlert('Error: ' + e.message, 'error');
  }
}

// WebSocket
window.addEventListener('ws:trade_opened', () => { if (_currentTab === 'open') loadOpen(); });
window.addEventListener('ws:trade_closed', () => { if (_currentTab === 'open') loadOpen(); });

// Init
loadOpen();
