/**
 * cycles.js — Cycle History page logic.
 */

// ── Formatters ────────────────────────────────────────────────────────────────

function fmtTime(iso) {
  if (!iso) return '—';
  return new Date(iso).toLocaleTimeString('en-IN', {
    hour: '2-digit', minute: '2-digit', second: '2-digit'
  });
}

function fmtCrore(val) {
  if (val === null || val === undefined) return '—';
  const sign = val >= 0 ? '+' : '-';
  return `${sign}₹${Math.abs(val).toFixed(0)}cr`;
}

function croreClass(val) {
  if (val === null || val === undefined) return '';
  return val >= 0 ? 'pos' : 'neg';
}

function fmtDuration(secs) {
  if (secs === null || secs === undefined) return '—';
  if (secs < 60) return `${secs.toFixed(0)}s`;
  return `${Math.floor(secs / 60)}m ${(secs % 60).toFixed(0)}s`;
}

function fmtNifty(price) {
  if (!price) return '—';
  return '₹' + parseFloat(price).toLocaleString('en-IN', {
    minimumFractionDigits: 0, maximumFractionDigits: 0
  });
}

// ── Regime helpers ─────────────────────────────────────────────────────────────

const REGIME_LABELS = {
  bull_trend:      '↑ Bull Trend',
  bear_trend:      '↓ Bear Trend',
  sideways:        '→ Sideways',
  high_volatility: '⚡ High Vol',
  low_volatility:  '😴 Low Vol',
  unknown:         '? Unknown',
};

const BIAS_LABELS = {
  long_preferred:  'Long Preferred',
  short_preferred: 'Short Preferred',
  neutral:         'Neutral',
  unknown:         '—',
};

function regimeBadge(trend) {
  const label = REGIME_LABELS[trend] || trend || '—';
  const cls = ['bull_trend','bear_trend','sideways','high_volatility','low_volatility']
    .includes(trend) ? trend : 'unknown';
  // Reuse existing badge classes mapped to regime colors
  const colorMap = {
    bull_trend:      'badge-approved',
    bear_trend:      'badge-rejected',
    sideways:        'badge-medium',
    high_volatility: 'badge-pending',
    low_volatility:  'badge-neutral',
    unknown:         'badge-neutral',
  };
  return `<span class="badge ${colorMap[cls] || 'badge-neutral'}">${label}</span>`;
}

function biasBadge(bias) {
  const label = BIAS_LABELS[bias] || bias || '—';
  const colorMap = {
    long_preferred:  'badge-bullish',
    short_preferred: 'badge-bearish',
    neutral:         'badge-neutral',
  };
  return `<span class="badge ${colorMap[bias] || 'badge-neutral'}">${label}</span>`;
}

// ── State ─────────────────────────────────────────────────────────────────────

let _cycles = [];

// ── Data loading ──────────────────────────────────────────────────────────────

async function loadCycles() {
  try {
    const res = await fetch('/api/cycles?limit=50');
    if (!res.ok) throw new Error(res.statusText);
    const data = await res.json();
    _cycles = data.cycles || [];
    render();
    document.getElementById('last-updated').textContent =
      'Updated ' + new Date().toLocaleTimeString('en-IN');
  } catch (e) {
    showAlert('Failed to load cycle history: ' + e.message, 'error');
  }
}

// ── Render ────────────────────────────────────────────────────────────────────

function render() {
  renderTopMetrics();
  renderTodayTotals();
  renderTickerBreakdown();
  renderFlowPanel();
  renderTable();
}

function renderTopMetrics() {
  if (!_cycles.length) return;
  const latest = _cycles[0];
  const regime = latest.market_regime || {};
  const flow   = latest.institutional_flow;

  // Regime
  const trend = regime.trend || 'unknown';
  const regimeEl = document.getElementById('m-regime');
  regimeEl.innerHTML = regimeBadge(trend);

  // NIFTY
  document.getElementById('m-nifty').textContent = fmtNifty(regime.nifty_price);

  // FII / DII
  const fiiEl = document.getElementById('m-fii');
  const diiEl = document.getElementById('m-dii');
  if (flow) {
    fiiEl.textContent = fmtCrore(flow.fii_net_crore);
    fiiEl.className   = 'metric-value ' + croreClass(flow.fii_net_crore);
    diiEl.textContent = fmtCrore(flow.dii_net_crore);
    diiEl.className   = 'metric-value ' + croreClass(flow.dii_net_crore);
  } else {
    fiiEl.textContent = '—';
    diiEl.textContent = '—';
  }

  // Duration
  document.getElementById('m-duration').textContent = fmtDuration(latest.duration_seconds);

  // Cycle count
  document.getElementById('m-count').textContent = _cycles.length;
}

function renderTodayTotals() {
  if (!_cycles.length) return;

  // Sum across all cycles today
  const totals = _cycles.reduce((acc, c) => {
    const t = c.tickers   || {};
    const d = c.decisions || {};
    acc.processed   += t.processed            || 0;
    acc.theses      += d.theses_generated     || 0;
    acc.approved    += d.theses_approved      || 0;
    acc.notrade     += d.no_trades            || 0;
    acc.skipPos     += t.skipped_positions    || 0;
    acc.skipEarn    += t.skipped_earnings     || 0;
    return acc;
  }, { processed: 0, theses: 0, approved: 0, notrade: 0, skipPos: 0, skipEarn: 0 });

  document.getElementById('t-processed').textContent = totals.processed;
  document.getElementById('t-theses').textContent    = totals.theses;
  document.getElementById('t-approved').textContent  = totals.approved;
  document.getElementById('t-notrade').textContent   = totals.notrade;
  document.getElementById('t-skip-pos').textContent  = totals.skipPos;
  document.getElementById('t-skip-earn').textContent = totals.skipEarn;
}

function renderTickerBreakdown() {
  const el = document.getElementById('ticker-breakdown');
  if (!_cycles.length) {
    el.innerHTML = '<div class="empty-state">No cycle data yet</div>';
    return;
  }

  const latest = _cycles[0];
  const lists  = latest.ticker_lists || {};

  const sections = [
    {
      label: 'Thesis Generated',
      tickers: lists.theses || [],
      badgeClass: 'badge-approved',
    },
    {
      label: 'No Trade',
      tickers: lists.no_trades || [],
      badgeClass: 'badge-neutral',
    },
    {
      label: 'Skipped — Open Position',
      tickers: lists.skipped_positions || [],
      badgeClass: 'badge-open',
    },
    {
      label: 'Skipped — Earnings Window',
      tickers: lists.skipped_earnings || [],
      badgeClass: 'badge-pending',
    },
  ];

  const hasAny = sections.some(s => s.tickers.length > 0);
  if (!hasAny) {
    el.innerHTML = '<div class="empty-state">No tickers processed in last cycle</div>';
    return;
  }

  el.innerHTML = sections
    .filter(s => s.tickers.length > 0)
    .map(s => `
      <div style="margin-bottom:14px">
        <div class="muted" style="font-size:11px;text-transform:uppercase;
          letter-spacing:.05em;margin-bottom:6px">
          ${s.label} (${s.tickers.length})
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:6px">
          ${s.tickers.map(t =>
            `<span class="badge ${s.badgeClass}">${t}</span>`
          ).join('')}
        </div>
      </div>
    `).join('');
}

function renderFlowPanel() {
  const el = document.getElementById('flow-panel');

  // Find most recent cycle with flow data
  const withFlow = _cycles.find(c => c.institutional_flow);
  if (!withFlow) {
    el.innerHTML = '<div class="empty-state">No institutional flow data yet</div>';
    return;
  }

  const flow   = withFlow.institutional_flow;
  const fiiPos = (flow.fii_net_crore || 0) >= 0;
  const diiPos = (flow.dii_net_crore || 0) >= 0;

  const moodLabels = {
    institutional_buying:    { label: 'Both Buying',         cls: 'badge-approved' },
    institutional_selling:   { label: 'Both Selling',        cls: 'badge-rejected' },
    mixed_fii_buy_dii_sell:  { label: 'FII Buy / DII Sell',  cls: 'badge-medium'   },
    mixed_fii_sell_dii_buy:  { label: 'FII Sell / DII Buy',  cls: 'badge-medium'   },
    neutral:                 { label: 'Neutral',              cls: 'badge-neutral'  },
    unknown:                 { label: 'Unknown',              cls: 'badge-neutral'  },
  };
  const mood = moodLabels[flow.mood] || { label: flow.mood || '—', cls: 'badge-neutral' };

  // Build a simple bar visualization
  const maxVal  = 5000; // ₹5000cr = full bar
  const fiiPct  = Math.min(100, Math.abs(flow.fii_net_crore || 0) / maxVal * 100).toFixed(0);
  const diiPct  = Math.min(100, Math.abs(flow.dii_net_crore || 0) / maxVal * 100).toFixed(0);

  el.innerHTML = `
    <div style="margin-bottom:16px">
      <span class="badge ${mood.cls}">${mood.label}</span>
      <span class="muted" style="font-size:12px;margin-left:8px">
        as of ${fmtTime(withFlow.completed_at)}
      </span>
    </div>

    <div style="margin-bottom:14px">
      <div style="display:flex;justify-content:space-between;
        font-size:11px;color:var(--text-dim);margin-bottom:4px">
        <span>FII/FPI</span>
        <span class="${croreClass(flow.fii_net_crore)}">${fmtCrore(flow.fii_net_crore)}</span>
      </div>
      <div class="quota-bar-bg">
        <div class="quota-bar ${fiiPos ? 'ok' : 'crit'}" style="width:${fiiPct}%"></div>
      </div>
    </div>

    <div style="margin-bottom:14px">
      <div style="display:flex;justify-content:space-between;
        font-size:11px;color:var(--text-dim);margin-bottom:4px">
        <span>DII</span>
        <span class="${croreClass(flow.dii_net_crore)}">${fmtCrore(flow.dii_net_crore)}</span>
      </div>
      <div class="quota-bar-bg">
        <div class="quota-bar ${diiPos ? 'ok' : 'crit'}" style="width:${diiPct}%"></div>
      </div>
    </div>

    <div class="muted" style="font-size:12px;margin-top:8px">
      Bar represents magnitude vs ₹5,000cr reference. Green = net buy, Red = net sell.
    </div>
  `;
}

function renderTable() {
  const body = document.getElementById('cycle-body');
  if (!_cycles.length) {
    body.innerHTML = '<tr><td colspan="14" class="empty-state">No cycles yet</td></tr>';
    return;
  }

  body.innerHTML = _cycles.map(c => {
    const t    = c.tickers   || {};
    const d    = c.decisions || {};
    const r    = c.market_regime || {};
    const flow = c.institutional_flow;

    return `<tr>
      <td style="white-space:nowrap">${fmtTime(c.started_at)}</td>
      <td>${regimeBadge(r.trend)}</td>
      <td>${biasBadge(r.bias)}</td>
      <td style="white-space:nowrap">${fmtNifty(r.nifty_price)}</td>
      <td class="${flow ? croreClass(flow.fii_net_crore) : ''}">
        ${flow ? fmtCrore(flow.fii_net_crore) : '—'}
      </td>
      <td class="${flow ? croreClass(flow.dii_net_crore) : ''}">
        ${flow ? fmtCrore(flow.dii_net_crore) : '—'}
      </td>
      <td>${t.processed ?? '—'}/${t.total ?? '—'}</td>
      <td>${d.theses_generated ?? '—'}</td>
      <td class="${(d.theses_approved || 0) > 0 ? 'pos' : ''}">${d.theses_approved ?? '—'}</td>
      <td class="${(d.theses_blocked_risk || 0) > 0 ? 'neg' : 'muted'}">${d.theses_blocked_risk ?? '—'}</td>
      <td class="muted">${d.no_trades ?? '—'}</td>
      <td class="muted">${t.skipped_positions ?? '—'}</td>
      <td class="muted">${t.skipped_earnings ?? '—'}</td>
      <td class="muted" style="white-space:nowrap">${fmtDuration(c.duration_seconds)}</td>
    </tr>`;
  }).join('');
}

// ── Alert ─────────────────────────────────────────────────────────────────────

function showAlert(msg, type = 'info') {
  const bar = document.getElementById('alert-bar');
  bar.textContent = msg;
  bar.className = 'alert-bar ' + type;
  setTimeout(() => bar.classList.add('hidden'), 6000);
}

// ── WebSocket refresh ─────────────────────────────────────────────────────────

window.addEventListener('ws:cycle_complete', () => loadCycles());

// ── Init ──────────────────────────────────────────────────────────────────────

loadCycles();
setInterval(loadCycles, 60_000);