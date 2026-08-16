// llama.cpp Token Tracker Client Application

let socket = null;
let currentChartType = 'realtime';
let chartInstance = null;
let realtimeDataBuffer = {
  labels: [],
  speed: [],
  promptSpeed: []
};
const MAX_REALTIME_POINTS = 40;

// Pricing Configuration
let pricingConfig = {
  modelName: "Claude Opus 4.6",
  inputCostPerM: 15.00,
  outputCostPerM: 75.00
};

const PRESETS = {
  "claude-opus-4.6": { name: "Claude Opus 4.6", input: 15.00, output: 75.00 },
  "claude-3.5-sonnet": { name: "Claude 3.5 Sonnet", input: 3.00, output: 15.00 },
  "gpt-4o": { name: "GPT-4o", input: 2.50, output: 10.00 },
  "qwen-max": { name: "Qwen-Max", input: 2.80, output: 8.40 },
  "claude-3.5-haiku": { name: "Claude 3.5 Haiku", input: 0.80, output: 4.00 },
  "gpt-4o-mini": { name: "GPT-4o Mini", input: 0.15, output: 0.60 },
};

let cachedEvents = [];

// DOM Elements
const el = {
  connectionBadge: document.getElementById('connectionBadge'),
  connectionText: document.getElementById('connectionText'),
  modelNameText: document.getElementById('modelNameText'),
  simToggle: document.getElementById('simToggle'),
  openSettingsBtn: document.getElementById('openSettingsBtn'),
  
  // Metric Cards
  liveSpeedVal: document.getElementById('liveSpeedVal'),
  liveSpeedBar: document.getElementById('liveSpeedBar'),
  promptSpeedVal: document.getElementById('promptSpeedVal'),
  activeSlotsBadge: document.getElementById('activeSlotsBadge'),
  
  todayTokensVal: document.getElementById('todayTokensVal'),
  todayRequestsCount: document.getElementById('todayRequestsCount'),
  todayPromptBar: document.getElementById('todayPromptBar'),
  todayCompBar: document.getElementById('todayCompBar'),
  todayPromptVal: document.getElementById('todayPromptVal'),
  todayCompVal: document.getElementById('todayCompVal'),
  
  sessionTokensVal: document.getElementById('sessionTokensVal'),
  sessionPromptBar: document.getElementById('sessionPromptBar'),
  sessionCompBar: document.getElementById('sessionCompBar'),
  sessionPromptVal: document.getElementById('sessionPromptVal'),
  sessionCompVal: document.getElementById('sessionCompVal'),
  resetSessionBtn: document.getElementById('resetSessionBtn'),
  
  savedCostVal: document.getElementById('savedCostVal'),
  comparisonModelTag: document.getElementById('comparisonModelTag'),
  lifetimeTokensVal: document.getElementById('lifetimeTokensVal'),
  
  // Slots
  slotsCountSubtitle: document.getElementById('slotsCountSubtitle'),
  slotsContainer: document.getElementById('slotsContainer'),
  
  // Chart Tabs
  chartTabs: document.querySelectorAll('.chart-tab'),
  chartCanvas: document.getElementById('telemetryChart'),
  
  // Table
  eventsTableBody: document.getElementById('eventsTableBody'),
  logSearchInput: document.getElementById('logSearchInput'),
  refreshLogsBtn: document.getElementById('refreshLogsBtn'),
  
  // Settings Modal
  settingsModal: document.getElementById('settingsModal'),
  closeSettingsBtn: document.getElementById('closeSettingsBtn'),
  cancelSettingsBtn: document.getElementById('cancelSettingsBtn'),
  saveSettingsBtn: document.getElementById('saveSettingsBtn'),
  settingLlamaUrl: document.getElementById('settingLlamaUrl'),
  settingPollInterval: document.getElementById('settingPollInterval'),
  settingComparisonPreset: document.getElementById('settingComparisonPreset'),
  settingInputCost: document.getElementById('settingInputCost'),
  settingOutputCost: document.getElementById('settingOutputCost'),
  clearHistoryBtn: document.getElementById('clearHistoryBtn'),
  
  toast: document.getElementById('toast')
};

// Initialize Application
document.addEventListener('DOMContentLoaded', () => {
  initChart();
  initWebSocket();
  loadSettings();
  loadEventsTable();
  bindEvents();
  
  // Periodic poll for logs & charts if tab is open
  setInterval(() => {
    if (currentChartType !== 'realtime') {
      loadChartData(currentChartType);
    }
  }, 10000);
});

// Bind Event Listeners
function bindEvents() {
  // Simulator Toggle
  el.simToggle.addEventListener('change', async () => {
    try {
      const resp = await fetch('/api/simulation', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: el.simToggle.checked })
      });
      const data = await resp.json();
      showToast(data.simulation_mode ? 'Test simulation activated' : 'Test simulation deactivated');
    } catch (e) {
      showToast('Error toggling simulation');
    }
  });

  // Session Reset
  el.resetSessionBtn.addEventListener('click', async () => {
    await fetch('/api/reset-session', { method: 'POST' });
    showToast('Session tokens reset to 0');
  });

  // Chart Tab Switching
  el.chartTabs.forEach(tab => {
    tab.addEventListener('click', () => {
      el.chartTabs.forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      currentChartType = tab.dataset.chart;
      loadChartData(currentChartType);
    });
  });

  // Search in Table
  el.logSearchInput.addEventListener('input', () => {
    renderEventsTable(cachedEvents, el.logSearchInput.value);
  });

  el.refreshLogsBtn.addEventListener('click', () => {
    loadEventsTable();
  });

  // Modal open/close
  el.openSettingsBtn.addEventListener('click', () => {
    el.settingsModal.classList.remove('hidden');
  });
  
  el.closeSettingsBtn.addEventListener('click', () => {
    el.settingsModal.classList.add('hidden');
  });
  
  el.cancelSettingsBtn.addEventListener('click', () => {
    el.settingsModal.classList.add('hidden');
  });

  // Preset Selection
  el.settingComparisonPreset.addEventListener('change', () => {
    const val = el.settingComparisonPreset.value;
    if (PRESETS[val]) {
      el.settingInputCost.value = PRESETS[val].input.toFixed(2);
      el.settingOutputCost.value = PRESETS[val].output.toFixed(2);
    }
  });

  // Save Settings
  el.saveSettingsBtn.addEventListener('click', saveSettings);

  // Clear Database History
  el.clearHistoryBtn.addEventListener('click', async () => {
    if (confirm('Are you sure you want to erase all token history and saved events? This cannot be undone.')) {
      await fetch('/api/clear-history', { method: 'POST' });
      showToast('Database history cleared');
      loadEventsTable();
      loadChartData(currentChartType);
      el.settingsModal.classList.add('hidden');
    }
  });
}

// WebSocket Telemetry Connection
function initWebSocket() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = `${protocol}//${window.location.host}/ws`;
  
  socket = new WebSocket(wsUrl);

  socket.onopen = () => {
    console.log('[WS] Connected to Token Tracker backend');
  };

  socket.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (data.type === 'telemetry') {
        updateUI(data);
      }
    } catch (e) {
      console.error('[WS] Error parsing telemetry', e);
    }
  };

  socket.onclose = () => {
    console.warn('[WS] Disconnected, reconnecting in 2s...');
    setTimeout(initWebSocket, 2000);
  };

  socket.onerror = (err) => {
    console.error('[WS] Error', err);
  };
}

// Update UI with Telemetry Packet
function updateUI(data) {
  const { server, live, session, today, lifetime } = data;
  
  // Connection Status
  if (server.is_connected) {
    el.connectionBadge.className = 'status-badge online';
    el.connectionText.textContent = `CONNECTED (${server.url.replace(/^https?:\/\//, '')})`;
  } else {
    el.connectionBadge.className = 'status-badge offline';
    const cleanUrl = server.url.replace(/^https?:\/\//, '');
    el.connectionText.textContent = `OFFLINE (Polling ${cleanUrl})`;
  }
  
  // Model Name
  el.modelNameText.textContent = server.model_name || 'Detecting...';
  el.simToggle.checked = server.simulation_mode;

  // Metric 1: Live Speed
  const currentSpeed = live.tok_per_sec || 0.0;
  el.liveSpeedVal.textContent = currentSpeed.toFixed(1);
  const maxScaleSpeed = 80.0;
  const speedPct = Math.min(100, (currentSpeed / maxScaleSpeed) * 100);
  el.liveSpeedBar.style.width = `${speedPct}%`;
  el.promptSpeedVal.textContent = (live.prompt_speed_tps || 0.0).toFixed(1);
  
  const activeCount = live.active_processing_count || 0;
  el.activeSlotsBadge.textContent = `${activeCount} active`;
  el.activeSlotsBadge.style.color = activeCount > 0 ? 'var(--accent-emerald)' : 'var(--text-secondary)';

  // Metric 2: Today's Tokens
  const todayTotal = today.total_tokens || 0;
  const todayPrompt = today.prompt_tokens || 0;
  const todayComp = today.completion_tokens || 0;
  
  el.todayTokensVal.textContent = formatNumber(todayTotal);
  el.todayRequestsCount.textContent = `${today.total_requests || 0} requests`;
  el.todayPromptVal.textContent = formatNumber(todayPrompt);
  el.todayCompVal.textContent = formatNumber(todayComp);
  
  if (todayTotal > 0) {
    const promptPct = (todayPrompt / todayTotal) * 100;
    el.todayPromptBar.style.width = `${promptPct}%`;
    el.todayCompBar.style.width = `${100 - promptPct}%`;
  } else {
    el.todayPromptBar.style.width = '50%';
    el.todayCompBar.style.width = '50%';
  }

  // Metric 3: Current Session
  const sessPrompt = session.prompt_tokens || 0;
  const sessComp = session.completion_tokens || 0;
  const sessTotal = session.total_tokens || 0;
  
  el.sessionTokensVal.textContent = formatNumber(sessTotal);
  el.sessionPromptVal.textContent = formatNumber(sessPrompt);
  el.sessionCompVal.textContent = formatNumber(sessComp);
  
  if (sessTotal > 0) {
    const sPromptPct = (sessPrompt / sessTotal) * 100;
    el.sessionPromptBar.style.width = `${sPromptPct}%`;
    el.sessionCompBar.style.width = `${100 - sPromptPct}%`;
  } else {
    el.sessionPromptBar.style.width = '50%';
    el.sessionCompBar.style.width = '50%';
  }

  // Metric 4: Value Saved
  const lifetimePrompt = lifetime.prompt_tokens || 0;
  const lifetimeComp = lifetime.completion_tokens || 0;
  const lifetimeTotal = lifetime.total_tokens || 0;
  el.lifetimeTokensVal.textContent = formatNumber(lifetimeTotal);

  const costSaved = calculateSavings(lifetimePrompt, lifetimeComp);
  el.savedCostVal.textContent = `$${costSaved.toFixed(2)}`;

  // Render Slots
  renderSlots(live.slots || [], live.total_slots || 1);

  // Update Realtime Chart
  if (currentChartType === 'realtime') {
    pushRealtimePoint(currentSpeed, live.prompt_speed_tps || 0);
  }
}

// Slot Monitor Card Rendering
function renderSlots(slots, totalConfigured) {
  el.slotsCountSubtitle.textContent = `${slots.length || totalConfigured} Slot(s) Active`;
  
  if (!slots || slots.length === 0) {
    el.slotsContainer.innerHTML = `
      <div class="slot-card idle">
        <div class="slot-top">
          <div class="slot-id font-mono">SLOT #0</div>
          <div class="slot-status-pill idle">IDLE</div>
        </div>
        <div class="slot-metrics">
          <div class="slot-metric-item"><span class="sm-label">Prompt</span><span class="sm-val font-mono">0 tok</span></div>
          <div class="slot-metric-item"><span class="sm-label">Decoded</span><span class="sm-val font-mono">0 tok</span></div>
          <div class="slot-metric-item"><span class="sm-label">Speed</span><span class="sm-val font-mono">0.0 tps</span></div>
        </div>
        <div class="context-bar-wrap">
          <div class="context-bar-label"><span>Context window (KV cache)</span><span class="font-mono">0% (0 / 4096)</span></div>
          <div class="context-progress-bg"><div class="context-progress-bar" style="width: 0%;"></div></div>
        </div>
      </div>
    `;
    return;
  }

  let html = '';
  slots.forEach(slot => {
    let stateClass = 'idle';
    let stateText = 'IDLE';
    let cardClass = 'slot-card';
    
    if (slot.state === 'GENERATING') {
      stateClass = 'generating';
      stateText = 'GENERATING';
      cardClass = 'slot-card active';
    } else if (slot.state === 'PROCESSING_PROMPT') {
      stateClass = 'prompt';
      stateText = 'PROCESSING PROMPT';
      cardClass = 'slot-card active';
    }

    const nCtx = slot.n_ctx || 4096;
    const usedTokens = (slot.n_prompt || 0) + (slot.n_decoded || 0);
    const ctxPercent = slot.context_usage_percent || 0.0;

    html += `
      <div class="${cardClass}">
        <div class="slot-top">
          <div class="slot-id font-mono">SLOT #${slot.slot_id} ${slot.id_task ? `<span class="text-muted">(Task #${slot.id_task})</span>` : ''}</div>
          <div class="slot-status-pill ${stateClass}">${stateText}</div>
        </div>
        <div class="slot-metrics">
          <div class="slot-metric-item">
            <span class="sm-label">Prompt</span>
            <span class="sm-val font-mono">${formatNumber(slot.n_prompt || 0)} tok</span>
          </div>
          <div class="slot-metric-item">
            <span class="sm-label">Decoded</span>
            <span class="sm-val font-mono">${formatNumber(slot.n_decoded || 0)} tok</span>
          </div>
          <div class="slot-metric-item">
            <span class="sm-label">Speed</span>
            <span class="sm-val font-mono">${(slot.current_speed_tps || 0.0).toFixed(1)} tps</span>
          </div>
        </div>
        <div class="context-bar-wrap">
          <div class="context-bar-label">
            <span>Context Window</span>
            <span class="font-mono">${ctxPercent}% (${formatNumber(usedTokens)} / ${formatNumber(nCtx)})</span>
          </div>
          <div class="context-progress-bg">
            <div class="context-progress-bar" style="width: ${Math.min(100, ctxPercent)}%;"></div>
          </div>
        </div>
      </div>
    `;
  });

  el.slotsContainer.innerHTML = html;
}

// Chart.js Setup & Modes
function initChart() {
  const ctx = el.chartCanvas.getContext('2d');
  
  // Dark Theme defaults
  Chart.defaults.color = '#94a3b8';
  Chart.defaults.font.family = "'Inter', sans-serif";
  Chart.defaults.font.size = 11;
  
  chartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        {
          label: 'Generation Speed (tok/s)',
          data: [],
          borderColor: '#10b981',
          backgroundColor: 'rgba(16, 185, 129, 0.12)',
          borderWidth: 2,
          fill: true,
          tension: 0.35,
          pointRadius: 2,
          pointHoverRadius: 5
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      scales: {
        x: {
          grid: { color: 'rgba(36, 47, 68, 0.5)' },
          ticks: { maxTicksLimit: 8 }
        },
        y: {
          beginAtZero: true,
          grid: { color: 'rgba(36, 47, 68, 0.5)' },
          ticks: {
            callback: (v) => `${v}`
          }
        }
      },
      plugins: {
        legend: {
          display: true,
          position: 'top',
          labels: { boxWidth: 12, font: { weight: 600 } }
        },
        tooltip: {
          backgroundColor: '#18202e',
          borderColor: '#242f44',
          borderWidth: 1,
          padding: 10,
          titleFont: { family: "'JetBrains Mono', monospace" },
          bodyFont: { family: "'JetBrains Mono', monospace" }
        }
      }
    }
  });
}

function pushRealtimePoint(speed, promptSpeed) {
  const now = new Date();
  const timeStr = `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
  
  realtimeDataBuffer.labels.push(timeStr);
  realtimeDataBuffer.speed.push(speed);
  
  if (realtimeDataBuffer.labels.length > MAX_REALTIME_POINTS) {
    realtimeDataBuffer.labels.shift();
    realtimeDataBuffer.speed.shift();
  }

  if (chartInstance && currentChartType === 'realtime') {
    chartInstance.config.type = 'line';
    chartInstance.data.labels = realtimeDataBuffer.labels;
    chartInstance.data.datasets = [
      {
        label: 'Generation Speed (tok/s)',
        data: realtimeDataBuffer.speed,
        borderColor: '#10b981',
        backgroundColor: 'rgba(16, 185, 129, 0.12)',
        borderWidth: 2,
        fill: true,
        tension: 0.35,
        pointRadius: 2
      }
    ];
    chartInstance.update('none');
  }
}

async function loadChartData(type) {
  if (type === 'realtime') {
    return;
  }
  
  if (type === 'hourly') {
    try {
      const resp = await fetch('/api/history/hourly?hours=24');
      const data = await resp.json();
      const rows = data.hourly || [];
      
      const labels = rows.map(r => r.hour_bucket.split(' ')[1] || r.hour_bucket);
      const promptTokens = rows.map(r => r.prompt_tokens);
      const compTokens = rows.map(r => r.completion_tokens);
      
      chartInstance.config.type = 'bar';
      chartInstance.data.labels = labels.length ? labels : ['No recent data'];
      chartInstance.data.datasets = [
        {
          label: 'Prompt Tokens (In)',
          data: promptTokens.length ? promptTokens : [0],
          backgroundColor: '#38bdf8',
          borderRadius: 4
        },
        {
          label: 'Completion Tokens (Out)',
          data: compTokens.length ? compTokens : [0],
          backgroundColor: '#10b981',
          borderRadius: 4
        }
      ];
      chartInstance.update();
    } catch (e) {
      console.error('Error loading hourly chart', e);
    }
  } else if (type === 'daily') {
    try {
      const resp = await fetch('/api/history/daily?days=30');
      const data = await resp.json();
      const rows = data.daily || [];
      
      const labels = rows.map(r => r.day_bucket);
      const promptTokens = rows.map(r => r.prompt_tokens);
      const compTokens = rows.map(r => r.completion_tokens);
      
      chartInstance.config.type = 'bar';
      chartInstance.data.labels = labels.length ? labels : ['No recent data'];
      chartInstance.data.datasets = [
        {
          label: 'Prompt Tokens (In)',
          data: promptTokens.length ? promptTokens : [0],
          backgroundColor: '#38bdf8',
          borderRadius: 4
        },
        {
          label: 'Completion Tokens (Out)',
          data: compTokens.length ? compTokens : [0],
          backgroundColor: '#10b981',
          borderRadius: 4
        }
      ];
      chartInstance.update();
    } catch (e) {
      console.error('Error loading daily chart', e);
    }
  }
}

// Generations Log Table
async function loadEventsTable() {
  try {
    const resp = await fetch('/api/events?limit=50');
    const data = await resp.json();
    cachedEvents = data.events || [];
    renderEventsTable(cachedEvents, el.logSearchInput.value);
  } catch (e) {
    console.error('Error loading events table', e);
  }
}

function renderEventsTable(events, filter = '') {
  const query = filter.toLowerCase().trim();
  const filtered = events.filter(ev => {
    if (!query) return true;
    return (
      (ev.model_name && ev.model_name.toLowerCase().includes(query)) ||
      ev.timestamp.toLowerCase().includes(query) ||
      String(ev.task_id).includes(query) ||
      String(ev.slot_id).includes(query)
    );
  });

  if (filtered.length === 0) {
    el.eventsTableBody.innerHTML = `
      <tr>
        <td colspan="9" class="text-center text-muted py-4">
          ${events.length === 0 ? 'No generation events recorded yet.' : 'No matching logs found.'}
        </td>
      </tr>
    `;
    return;
  }

  let html = '';
  filtered.forEach(ev => {
    const dt = new Date(ev.timestamp);
    const dateStr = `${pad(dt.getHours())}:${pad(dt.getMinutes())}:${pad(dt.getSeconds())} (${pad(dt.getMonth()+1)}/${pad(dt.getDate())})`;
    
    html += `
      <tr>
        <td>${dateStr}</td>
        <td>Slot #${ev.slot_id}</td>
        <td>#${ev.task_id}</td>
        <td class="text-sky">${formatNumber(ev.prompt_tokens)}</td>
        <td class="text-emerald">${formatNumber(ev.completion_tokens)}</td>
        <td><strong>${formatNumber(ev.total_tokens)}</strong></td>
        <td>${(ev.duration_sec || 0).toFixed(2)}s</td>
        <td>${(ev.completion_speed_tps || 0).toFixed(1)}</td>
        <td class="text-muted">${ev.model_name || 'llama.cpp'}</td>
      </tr>
    `;
  });

  el.eventsTableBody.innerHTML = html;
}

// Settings Loading & Saving
async function loadSettings() {
  try {
    const resp = await fetch('/api/settings');
    const data = await resp.json();
    const s = data.settings || {};
    
    if (s.llama_url) el.settingLlamaUrl.value = s.llama_url;
    if (s.poll_interval_ms) el.settingPollInterval.value = s.poll_interval_ms;
    if (s.cost_input_per_m) el.settingInputCost.value = parseFloat(s.cost_input_per_m).toFixed(2);
    if (s.cost_output_per_m) el.settingOutputCost.value = parseFloat(s.cost_output_per_m).toFixed(2);
    
    pricingConfig.inputCostPerM = parseFloat(s.cost_input_per_m || 15.00);
    pricingConfig.outputCostPerM = parseFloat(s.cost_output_per_m || 75.00);
    pricingConfig.modelName = s.comparison_model || "Claude Opus 4.6";
    el.comparisonModelTag.textContent = `vs ${pricingConfig.modelName}`;
  } catch (e) {
    console.error('Error loading settings', e);
  }
}

async function saveSettings() {
  const payload = {
    llama_url: el.settingLlamaUrl.value.trim(),
    poll_interval_ms: parseInt(el.settingPollInterval.value, 10),
    comparison_model: el.settingComparisonPreset.options[el.settingComparisonPreset.selectedIndex].text.split(' (')[0],
    cost_input_per_m: parseFloat(el.settingInputCost.value),
    cost_output_per_m: parseFloat(el.settingOutputCost.value)
  };

  try {
    const resp = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (resp.ok) {
      pricingConfig.inputCostPerM = payload.cost_input_per_m;
      pricingConfig.outputCostPerM = payload.cost_output_per_m;
      pricingConfig.modelName = payload.comparison_model;
      el.comparisonModelTag.textContent = `vs ${pricingConfig.modelName}`;
      
      el.settingsModal.classList.add('hidden');
      showToast('Settings saved successfully');
    }
  } catch (e) {
    showToast('Failed to save settings');
  }
}

// Cost Calculation Helper
function calculateSavings(promptTokens, compTokens) {
  const inputCost = (promptTokens / 1_000_000) * pricingConfig.inputCostPerM;
  const outputCost = (compTokens / 1_000_000) * pricingConfig.outputCostPerM;
  return inputCost + outputCost;
}

// Utilities
function formatNumber(num) {
  return (num || 0).toLocaleString();
}

function pad(n) {
  return n < 10 ? '0' + n : n;
}

function showToast(msg) {
  el.toast.textContent = msg;
  el.toast.classList.remove('hidden');
  setTimeout(() => {
    el.toast.classList.add('hidden');
  }, 2800);
}
