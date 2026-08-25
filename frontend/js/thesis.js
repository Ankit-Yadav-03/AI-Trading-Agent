/**
 * thesis.js — Thesis review page logic.
 */
let _currentTab = 'pending';
let _selectedThesisId = null;

// ── Currency formatter — market-aware ────────────────────────────────────
const _market = window.__MARKET__ || 'india';
const _currency = _market === 'us' ? 'USD' : 'INR';
const _locale   = _market === 'us' ? 'en-US' : 'en-IN';

const fmt = {
  money: (v) => v == null ? '—' : new Intl.NumberFormat(_locale, {
    style: 'currency', currency: _currency,
    minimumFractionDigits: 2, maximumFractionDigits: 2
  }).format(parseFloat(v)),
  pct:  (v) => v == null ? '—' : (parseFloat(v) * 100).toFixed(2) + '%',
  date: (s) => s ? new Date(s).toLocaleString() : '—',
  rr:   (v) => v == null ? '—' : parseFloat(v).toFixed(2) + ':1',
};

function showAlert(msg, type = 'info') {
  const bar = document.getElementById('alert-bar');
  bar.textContent = msg;
  bar.className = 'alert-bar ' + type;
  setTimeout(() => bar.classList.add('hidden'), 5000);
}

function switchTab(tab) {
  _currentTab = tab;
  document.querySelectorAll('.tab').forEach((t, i) => t.classList.toggle('active', i === (tab === 'pending' ? 0 : 1)));
  document.getElementById('tab-pending').classList.toggle('hidden', tab !== 'pending');
  document.getElementById('tab-all').classList.toggle('hidden', tab !== 'all');
  if (tab === 'pending') loadPending();
  else loadHistory();
}

async function loadPending() {
  const container = document.getElementById('pending-list');
  container.innerHTML = '<div class="empty-state loading-pulse">Loading…</div>';
  try {
    const res = await fetch('/api/thesis/pending');
    const d = await res.json();
    if (d.theses.length === 0) {
      container.innerHTML = '<div class="empty-state muted">No pending theses — analysis cycle will generate new ones when signals align.</div>';
      return;
    }
    container.innerHTML = d.theses.map(t => renderThesisCard(t)).join('');
  } catch (e) {
    container.innerHTML = '<div class="empty-state" style="color:var(--red)">Error: ' + e.message + '</div>';
  }
}

async function loadHistory() {
  const container = document.getElementById('history-list');
  container.innerHTML = '<div class="empty-state loading-pulse">Loading…</div>';
  const status = document.getElementById('filter-status').value;
  const url = '/api/thesis/history/all?limit=50' + (status ? '&status=' + status : '');
  try {
    const res = await fetch(url);
    const d = await res.json();
    if (d.theses.length === 0) {
      container.innerHTML = '<div class="empty-state muted">No theses found.</div>';
      return;
    }
    container.innerHTML = d.theses.map(t => renderThesisCard(t)).join('');
  } catch (e) {
    container.innerHTML = '<div class="empty-state" style="color:var(--red)">Error: ' + e.message + '</div>';
  }
}

function renderThesisCard(t) {
  const isPending = t.status === 'pending';
  const rr = t.risk_reward_ratio ? parseFloat(t.risk_reward_ratio).toFixed(2) + ':1' : '—';

  // Decision audit row — show for approved/rejected history cards
  let auditRow = '';
  if (t.status === 'approved' && t.approved_by) {
    const byLabel = t.approved_by === 'auto' ? '🤖 Auto-approved' : '👤 You approved';
    auditRow = `<div class="audit-row muted" style="font-size:12px;margin-top:6px">
      <span>${byLabel}</span>
      ${t.approval_notes ? `<span style="margin-left:8px">· ${t.approval_notes}</span>` : ''}
    </div>`;
  } else if (t.status === 'rejected' && t.rejected_reason) {
    const byLabel = t.approved_by === 'user' ? '👤 You rejected' : '⚙️ System rejected';
    auditRow = `<div class="audit-row muted" style="font-size:12px;margin-top:6px">
      <span>${byLabel} · ${t.rejected_reason}</span>
    </div>`;
  }

  return `<div class="thesis-card" id="thesis-${t.id}">
    <div class="thesis-card-header">
      <span class="thesis-ticker">${t.ticker}</span>
      <span class="badge badge-${t.direction}">${t.direction}</span>
      <span class="badge badge-${t.conviction}">${t.conviction}</span>
      <span class="badge badge-${t.status}">${t.status}</span>
      <div class="thesis-actions">
        <button class="btn btn-ghost btn-sm" onclick="openThesisDetail('${t.id}')">Details</button>
        ${isPending ? `
          <button class="btn btn-primary btn-sm" onclick="approveThesis('${t.id}', event)">✓ Approve</button>
          <button class="btn btn-danger btn-sm" onclick="openRejectModal('${t.id}')">✕ Reject</button>
        ` : ''}
      </div>
    </div>
    <div class="thesis-meta">
      <span>Entry: <strong>${fmt.money(t.entry_price_target)}</strong></span>
      <span>Stop: <strong class="neg">${fmt.money(t.stop_loss)}</strong></span>
      <span>Target: <strong class="pos">${fmt.money(t.take_profit)}</strong></span>
      <span>R:R <strong>${rr}</strong></span>
      <span>${t.position_size_shares} shares</span>
      <span>Cost: ${fmt.money(t.estimated_transaction_cost)}</span>
      ${t.market_regime ? `<span>Regime: ${t.market_regime}</span>` : ''}
      <span class="muted">${fmt.date(t.created_at)}</span>
    </div>
    ${auditRow}
  </div>`;
}

async function openThesisDetail(id) {
  _selectedThesisId = id;
  try {
    const res = await fetch('/api/thesis/' + id);
    const t = await res.json();
    document.getElementById('modal-title').textContent = t.ticker + ' — ' + t.direction.toUpperCase();

    const isPending = t.status === 'pending';

    // Audit trail block for the detail modal — shown on history view
    let auditDetail = '';
    if (!isPending) {
      if (t.status === 'approved') {
        const byLabel = t.approved_by === 'auto' ? '🤖 Auto-approved' : '👤 Approved by you';
        auditDetail = `<div style="margin-bottom:10px;padding:8px;background:var(--surface2);border-radius:4px;font-size:13px">
          <span class="muted">${byLabel}</span>
          ${t.approval_notes ? `<div style="margin-top:4px">${t.approval_notes}</div>` : '<div class="muted" style="margin-top:4px">No notes recorded</div>'}
        </div>`;
      } else if (t.status === 'rejected') {
        const byLabel = t.approved_by === 'user' ? '👤 Rejected by you' : '⚙️ System rejected';
        auditDetail = `<div style="margin-bottom:10px;padding:8px;background:var(--surface2);border-radius:4px;font-size:13px">
          <span class="muted">${byLabel}</span>
          ${t.rejected_reason ? `<div style="margin-top:4px">${t.rejected_reason}</div>` : ''}
        </div>`;
      }
    }

    document.getElementById('modal-body').innerHTML = `
      <div class="detail-grid">
        <div class="detail-item"><div class="dk">Direction</div><div class="dv"><span class="badge badge-${t.direction}">${t.direction}</span></div></div>
        <div class="detail-item"><div class="dk">Conviction</div><div class="dv"><span class="badge badge-${t.conviction}">${t.conviction}</span></div></div>
        <div class="detail-item"><div class="dk">Status</div><div class="dv"><span class="badge badge-${t.status}">${t.status}</span></div></div>
        <div class="detail-item"><div class="dk">Entry Target</div><div class="dv">${fmt.money(t.entry_price_target)}</div></div>
        <div class="detail-item"><div class="dk">Stop Loss</div><div class="dv neg">${fmt.money(t.stop_loss)}</div></div>
        <div class="detail-item"><div class="dk">Take Profit</div><div class="dv pos">${fmt.money(t.take_profit)}</div></div>
        <div class="detail-item"><div class="dk">Position Size</div><div class="dv">${t.position_size_shares} shares (${t.position_size_pct ? (t.position_size_pct * 100).toFixed(1) : '?'}%)</div></div>
        <div class="detail-item"><div class="dk">Risk:Reward</div><div class="dv">${t.risk_reward_ratio ? parseFloat(t.risk_reward_ratio).toFixed(2) + ':1' : '—'}</div></div>
        <div class="detail-item"><div class="dk">Est. Cost</div><div class="dv">${fmt.money(t.estimated_transaction_cost)}</div></div>
        <div class="detail-item"><div class="dk">Market</div><div class="dv">${(t.market || '').toUpperCase()}</div></div>
        <div class="detail-item"><div class="dk">Regime</div><div class="dv">${t.market_regime || '—'}</div></div>
        <div class="detail-item"><div class="dk">Created</div><div class="dv">${fmt.date(t.created_at)}</div></div>
      </div>
      ${t.primary_risk ? `<div style="margin-bottom:10px"><span class="muted">Primary risk:</span> ${t.primary_risk}</div>` : ''}
      ${t.invalidation_condition ? `<div style="margin-bottom:10px"><span class="muted">Invalidation:</span> ${t.invalidation_condition}</div>` : ''}
      ${auditDetail}
      <div class="thesis-full-text">${t.thesis_text || 'No thesis text'}</div>
    `;

    // Modal footer: pending shows approve notes input + both buttons
    // History shows close only
    document.getElementById('modal-footer').innerHTML = isPending ? `
      <div style="width:100%;margin-bottom:8px">
        <input id="approve-notes-modal"
          class="reject-input"
          placeholder="Approval reasoning (Phase 0 audit — e.g. MACD aligned, sector outperforming, clean R:R)…"
          style="width:100%;box-sizing:border-box;margin-bottom:6px"
        />
        <input id="reject-reason-modal"
          class="reject-input"
          placeholder="Rejection reason (required to reject)…"
          style="width:100%;box-sizing:border-box"
        />
      </div>
      <button class="btn btn-danger" onclick="rejectFromModal()">✕ Reject</button>
      <button class="btn btn-primary" onclick="approveThesis('${t.id}')">✓ Approve</button>
    ` : `<button class="btn btn-ghost" onclick="closeModal()">Close</button>`;

    document.getElementById('thesis-modal').classList.remove('hidden');
  } catch (e) {
    showAlert('Failed to load thesis: ' + e.message, 'error');
  }
}

function closeModal() {
  document.getElementById('thesis-modal').classList.add('hidden');
  _selectedThesisId = null;
}

async function approveThesis(id, event) {
  if (event) event.stopPropagation();

  // Modal path: read from inline notes input
  // Card quick-approve path: prompt (modal not open)
  let notes = null;
  const inlineInput = document.getElementById('approve-notes-modal');
  if (inlineInput) {
    notes = inlineInput.value.trim() || null;
  } else {
    const input = prompt(
      'Approve this thesis?\n\nEnter your reasoning (Phase 0 audit log):\nExample: "MACD accelerating, sector outperforming, R:R clean"',
      ''
    );
    if (input === null) return; // user cancelled
    notes = input.trim() || null;
  }

  if (!notes) {
    const proceed = confirm(
      'No approval notes entered.\n\n' +
      'Phase 0 requires logging your reasoning for each decision.\n\n' +
      'Proceed without notes?'
    );
    if (!proceed) return;
  }

  try {
    const res = await fetch('/api/thesis/' + id + '/approve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ notes: notes || null })
    });
    const d = await res.json();
    if (!res.ok) { showAlert(d.detail || 'Approval failed', 'error'); return; }
    showAlert('Thesis approved' + (notes ? ' — notes saved' : ' (no notes logged)'), 'success');
    closeModal();
    loadPending();
  } catch (e) {
    showAlert('Error: ' + e.message, 'error');
  }
}

function openRejectModal(id) {
  openThesisDetail(id);
}

async function rejectFromModal() {
  const reason = document.getElementById('reject-reason-modal')?.value?.trim();
  if (!reason) { showAlert('Rejection reason is required', 'error'); return; }
  if (!_selectedThesisId) return;
  try {
    const res = await fetch('/api/thesis/' + _selectedThesisId + '/reject', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reason })
    });
    const d = await res.json();
    if (!res.ok) { showAlert(d.detail || 'Rejection failed', 'error'); return; }
    showAlert('Thesis rejected', 'success');
    closeModal();
    loadPending();
  } catch (e) {
    showAlert('Error: ' + e.message, 'error');
  }
}

// WebSocket: new thesis auto-refresh
window.addEventListener('ws:new_thesis', () => { if (_currentTab === 'pending') loadPending(); });

// Init
loadPending();