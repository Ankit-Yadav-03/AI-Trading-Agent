/**
 * dashboard.js — Dashboard page logic.
 */
// Detect market from API response — set once on first load
let _market = 'india'; // default assumption until API confirms
const _currencyMap = { india: 'INR', us: 'USD' };
const _localeMap   = { india: 'en-IN', us: 'en-US' };

function _makeFmt(market) {
  const currency = _currencyMap[market] || 'INR';
  const locale   = _localeMap[market]   || 'en-IN';
  return {
    money: (v) => v == null ? '—' : new Intl.NumberFormat(locale, {
      style: 'currency', currency, minimumFractionDigits: 2, maximumFractionDigits: 2
    }).format(parseFloat(v)),
    pct:  (v) => v == null ? '—' : (v >= 0 ? '+' : '') + parseFloat(v).toFixed(2) + '%',
    num:  (v) => v == null ? '—' : parseInt(v).toLocaleString(),
    date: (s) => s ? new Date(s).toLocaleString() : '—',
  };
}

let fmt = _makeFmt(_market); // will be replaced after first API call

function colorPnl(el, val) {
  if (val == null) return;
  el.className = 'metric-value ' + (val > 0 ? 'pos' : val < 0 ? 'neg' : '');
}

async function loadDashboard() {
  try {
    const res = await fetch('/api/dashboard/summary');
    if (!res.ok) throw new Error(res.statusText);
    const d = await res.json();
    // Update formatter to match actual market from API
    if (d.market && d.market !== _market) {
      _market = d.market;
      fmt = _makeFmt(_market);
    }

    // Portfolio strip
    document.getElementById('portfolio-value').textContent = fmt.money(d.portfolio.total_value);
    document.getElementById('cash').textContent = fmt.money(d.portfolio.cash);
    document.getElementById('open-positions').textContent = d.portfolio.open_positions;
    document.getElementById('pending-theses').textContent = d.stats.pending_theses;

    const dayPnlEl = document.getElementById('day-pnl');
    dayPnlEl.textContent = fmt.money(d.portfolio.day_pnl) + ' (' + fmt.pct(d.portfolio.day_pnl_pct) + ')';
    colorPnl(dayPnlEl, d.portfolio.day_pnl);

    const netPnlEl = document.getElementById('total-net-pnl');
    netPnlEl.textContent = fmt.money(d.stats.total_net_pnl);
    colorPnl(netPnlEl, d.stats.total_net_pnl);

    // Halt banner
    const haltBanner = document.getElementById('halt-banner');
    haltBanner.classList.toggle('hidden', !d.system.halt_flag);

    // Positions table
    const tbody = document.getElementById('positions-body');
    if (d.portfolio.positions.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty-state muted">No open positions</td></tr>';
    } else {
      tbody.innerHTML = d.portfolio.positions.map(p => {
        const pnlClass = p.unrealized_pnl >= 0 ? 'pos' : 'neg';
        return `<tr>
          <td><strong>${p.ticker}</strong></td>
          <td><span class="badge badge-${p.direction || 'long'}">${p.direction || 'long'}</span></td>
          <td>${p.qty}</td>
          <td>${fmt.money(p.avg_entry)}</td>
          <td>${fmt.money(p.current)}</td>
          <td class="${pnlClass}">${fmt.money(p.unrealized_pnl)} (${fmt.pct(p.unrealized_pnl_pct)})</td>
          <td>${fmt.money(p.market_value)}</td>
        </tr>`;
      }).join('');
    }

    // Recent theses
    const recentDiv = document.getElementById('recent-theses');
    if (d.recent_theses.length === 0) {
      recentDiv.innerHTML = '<div class="empty-state muted">No theses yet — add tickers to watchlist and run an analysis cycle</div>';
    } else {
      recentDiv.innerHTML = d.recent_theses.map(t => `
        <div class="thesis-card">
          <div class="thesis-card-header">
            <span class="thesis-ticker">${t.ticker}</span>
            <span class="badge badge-${t.direction}">${t.direction}</span>
            <span class="badge badge-${t.conviction}">${t.conviction}</span>
            <span class="badge badge-${t.status}">${t.status}</span>
            <a href="/thesis" class="link-small" style="margin-left:auto">Review →</a>
          </div>
          <div class="muted" style="font-size:12px">${fmt.date(t.created_at)}</div>
        </div>
      `).join('');
    }

    // Quota grid
    renderQuota(d.quota);

    // System info
    document.getElementById('system-info').innerHTML = `
      <div class="kv"><div class="k">Market</div><div class="v">${d.market.toUpperCase()}</div></div>
      <div class="kv"><div class="k">Broker</div><div class="v">${d.broker}</div></div>
      <div class="kv"><div class="k">Timezone</div><div class="v">${d.system.market_timezone}</div></div>
      <div class="kv"><div class="k">Closed Trades</div><div class="v">${d.stats.closed_trades}</div></div>
    `;
  } catch (e) {
    showAlert('Failed to load dashboard: ' + e.message, 'error');
  }
}

function renderQuota(quota) {
  const grid = document.getElementById('quota-grid');
  if (!quota || Object.keys(quota).length === 0) {
    grid.innerHTML = '<div class="empty-state muted">Quota data unavailable</div>';
    return;
  }
  grid.innerHTML = Object.entries(quota).map(([tier, info]) => {
    const pct = info.pct_used || 0;
    const barClass = pct >= 90 ? 'crit' : pct >= 70 ? 'warn' : 'ok';
    const barWidth = Math.min(100, pct).toFixed(0);
    return `<div class="quota-item">
      <div class="quota-tier">${tier}</div>
      <div class="quota-nums">
        <span>${info.calls_used} / ${info.calls_limit === 9999999 ? '∞' : info.calls_limit}</span>
        <span>${pct.toFixed(0)}%</span>
      </div>
      <div class="quota-bar-bg"><div class="quota-bar ${barClass}" style="width:${barWidth}%"></div></div>
      <div class="muted" style="font-size:11px">${info.tokens_used.toLocaleString()} tokens</div>
    </div>`;
  }).join('');
}

function showAlert(msg, type = 'info') {
  const bar = document.getElementById('alert-bar');
  bar.textContent = msg;
  bar.className = 'alert-bar ' + type;
  setTimeout(() => bar.classList.add('hidden'), 6000);
}

async function clearHalt() {
  try {
    const res = await fetch('/api/dashboard/clear-halt', { method: 'POST' });
    const d = await res.json();
    showAlert(d.message, 'success');
    loadDashboard();
  } catch (e) {
    showAlert('Failed to clear halt: ' + e.message, 'error');
  }
}

// Listen for WebSocket events to auto-refresh
window.addEventListener('ws:new_thesis', () => loadDashboard());
window.addEventListener('ws:trade_opened', () => loadDashboard());
window.addEventListener('ws:trade_closed', () => loadDashboard());
window.addEventListener('ws:cycle_complete', () => loadDashboard());

// Initial load + auto-refresh every 60 seconds
loadDashboard();
setInterval(loadDashboard, 60000);
