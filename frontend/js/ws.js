/**
 * ws.js — WebSocket client.
 * Auto-reconnects every 5 seconds on disconnect.
 * Dispatches custom events for each message type.
 */
(function () {
  let _ws = null;
  let _reconnectTimer = null;
  const WS_URL = `ws://${location.host}/ws`;
  const DOT = document.getElementById('ws-status');

  function connect() {
    if (_ws && (_ws.readyState === WebSocket.OPEN || _ws.readyState === WebSocket.CONNECTING)) return;
    _ws = new WebSocket(WS_URL);

    _ws.addEventListener('open', () => {
      setDot(true);
      clearTimeout(_reconnectTimer);
      // Keep-alive ping every 20s
      _ws._pingInterval = setInterval(() => {
        if (_ws.readyState === WebSocket.OPEN) _ws.send('ping');
      }, 20000);
    });

    _ws.addEventListener('message', (e) => {
      if (e.data === 'pong') return;
      try {
        const msg = JSON.parse(e.data);
        window.dispatchEvent(new CustomEvent('ws:' + msg.type, { detail: msg }));
        window.dispatchEvent(new CustomEvent('ws:any', { detail: msg }));
      } catch (_) { /* ignore non-JSON */ }
    });

    _ws.addEventListener('close', () => {
      setDot(false);
      clearInterval(_ws._pingInterval);
      _reconnectTimer = setTimeout(connect, 5000);
    });

    _ws.addEventListener('error', () => {
      _ws.close();
    });
  }

  function setDot(connected) {
    if (!DOT) return;
    DOT.className = 'ws-dot ' + (connected ? 'connected' : 'disconnected');
    DOT.title = connected ? 'Connected' : 'Disconnected';
  }

  connect();
  window._wsConnect = connect;
})();

// ── Global market config — read once, used by all fmt blocks ─────────────
(async () => {
  try {
    const r = await fetch('/api/system/health');
    if (r.ok) {
      const d = await r.json();
      window.__MARKET__ = (d.market || 'india').toLowerCase();
    } else {
      window.__MARKET__ = 'india';
    }
  } catch (_) {
    window.__MARKET__ = 'india';
  }
})();