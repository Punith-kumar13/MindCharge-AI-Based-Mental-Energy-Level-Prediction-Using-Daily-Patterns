const form = document.getElementById("predict-form");
const systemStatus = document.getElementById("system-status");
const predictionEl = document.getElementById("prediction");
const confidenceEl = document.getElementById("confidence");
const ratioAlphaEl = document.getElementById("ratio-alpha");
const ratioBetaEl = document.getElementById("ratio-beta");
const lastRunEl = document.getElementById("last-run");
const fileInputSection = document.getElementById("file-input");
const numericInputs = document.getElementById("numeric-inputs");

const sliders = ["sleep_duration", "screen_time", "activity_level"];

sliders.forEach((name) => {
  const input = document.querySelector(`input[name='${name}']`);
  const output = document.getElementById(`${name}_value`);
  if (input && output) {
    output.textContent = Number(input.value).toFixed(1);
    input.addEventListener("input", () => {
      output.textContent = Number(input.value).toFixed(1);
    });
  }
});

let probChart = null;
const probCanvas = document.getElementById("probChart");
if (probCanvas && window.Chart) {
  const ctx = probCanvas.getContext("2d");
  probChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: ["LOW", "MEDIUM", "HIGH"],
      datasets: [
        {
          label: "Probability",
          data: [0, 0, 0],
          backgroundColor: ["#1bb19d", "#4be4a7", "#2ed9c3"],
          borderRadius: 8,
        },
      ],
    },
    options: {
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, max: 1 } },
    },
  });
}

let historyChart = null;
const historyCanvas = document.getElementById("historyChart");
if (historyCanvas && window.Chart) {
  const historyCtx = historyCanvas.getContext("2d");
  historyChart = new Chart(historyCtx, {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Confidence",
          data: [],
          borderColor: "#2ed9c3",
          backgroundColor: "rgba(46, 217, 195, 0.2)",
          tension: 0.3,
          fill: true,
        },
      ],
    },
    options: {
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, max: 1 } },
    },
  });
}

let distributionChart = null;
const distCanvas = document.getElementById("distributionChart");
if (distCanvas && window.Chart) {
  const distCtx = distCanvas.getContext("2d");
  distributionChart = new Chart(distCtx, {
    type: "bar",
    data: {
      labels: ["LOW", "MEDIUM", "HIGH"],
      datasets: [
        {
          label: "Count",
          data: [0, 0, 0],
          backgroundColor: ["#1bb19d", "#4be4a7", "#2ed9c3"],
          borderRadius: 8,
        },
      ],
    },
    options: {
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true } },
    },
  });
}

async function checkHealth() {
  try {
    const response = await fetch("/health");
    systemStatus.textContent = response.ok ? "Online" : "Offline";
  } catch (err) {
    systemStatus.textContent = "Offline";
  }
}

async function loadModelInfo() {
  try {
    const response = await fetch("/model-info");
    if (!response.ok) return;
    const data = await response.json();
    const defaults = data.feature_defaults || {};
    Object.entries(defaults).forEach(([key, value]) => {
      const input = document.querySelector(`[name='${key}']`);
      if (input) {
        input.value = value;
        const sliderValue = document.getElementById(`${key}_value`);
        if (sliderValue) {
          sliderValue.textContent = Number(value).toFixed(1);
        }
      }
    });
  } catch (err) {
    // silent fallback
  }
}

async function loadHistory() {
  try {
    const response = await fetch("/history?limit=200");
    if (!response.ok) return;
    const data = await response.json();
    const items = data.items || [];

    if (historyChart) {
      const labels = items.map((item) => new Date(item.created_at).toLocaleTimeString()).reverse();
      const confidences = items.map((item) => item.confidence).reverse();
      historyChart.data.labels = labels;
      historyChart.data.datasets[0].data = confidences;
      historyChart.update();
    }

    if (distributionChart) {
      const counts = { LOW: 0, MEDIUM: 0, HIGH: 0 };
      items.forEach((item) => {
        if (counts[item.prediction] !== undefined) {
          counts[item.prediction] += 1;
        }
      });
      distributionChart.data.datasets[0].data = [
        counts.LOW,
        counts.MEDIUM,
        counts.HIGH,
      ];
      distributionChart.update();
    }

    updateInsights(items);
    updateHistoryTable(items);
  } catch (err) {
    // silent
  }
}

function updateInsights(items) {
  const totalEl = document.getElementById("total-predictions");
  const commonEl = document.getElementById("common-level");
  const avgEl = document.getElementById("avg-confidence");
  const trendEl = document.getElementById("last-trend");
  const latestEl = document.getElementById("latest-time");

  if (!items.length || !totalEl) {
    if (totalEl) totalEl.textContent = "0";
    if (commonEl) commonEl.textContent = "--";
    if (avgEl) avgEl.textContent = "--";
    if (trendEl) trendEl.textContent = "--";
    if (latestEl) latestEl.textContent = "--";
    return;
  }

  const total = items.length;
  const avg = items.reduce((acc, item) => acc + item.confidence, 0) / total;
  const counts = items.reduce(
    (acc, item) => {
      acc[item.prediction] = (acc[item.prediction] || 0) + 1;
      return acc;
    },
    { LOW: 0, MEDIUM: 0, HIGH: 0 }
  );
  const common = Object.keys(counts).reduce((a, b) => (counts[a] >= counts[b] ? a : b));
  const last7 = items.slice(0, 7).map((item) => item.prediction);
  const trend = last7.length ? last7.reverse().join(" → ") : "--";
  const latest = new Date(items[0].created_at).toLocaleString();

  totalEl.textContent = total;
  commonEl.textContent = common;
  avgEl.textContent = avg.toFixed(2);
  trendEl.textContent = trend;
  latestEl.textContent = latest;
}

function updateHistoryTable(items) {
  const body = document.querySelector("#history-table tbody");
  if (!body) return;
  body.innerHTML = "";
  items.slice(0, 25).forEach((item) => {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${new Date(item.created_at).toLocaleString()}</td>
      <td>${item.prediction}</td>
      <td>${item.confidence.toFixed(2)}</td>
    `;
    body.appendChild(row);
  });
}

function getFormMode() {
  const selected = document.querySelector("input[name='inputMode']:checked");
  return selected ? selected.value : "numeric";
}

function updateMode() {
  const mode = getFormMode();
  if (mode === "file") {
    fileInputSection.style.display = "block";
    numericInputs.style.display = "none";
  } else {
    fileInputSection.style.display = "none";
    numericInputs.style.display = "grid";
  }
}

function buildPayload(formData) {
  const payload = {};
  formData.forEach((value, key) => {
    payload[key] = value;
  });
  return payload;
}

function updateResults(data, input) {
  predictionEl.textContent = data.prediction || "--";
  confidenceEl.textContent = data.confidence ? data.confidence.toFixed(2) : "--";

  if (data.class_probabilities && probChart) {
    const probs = [
      data.class_probabilities.LOW || 0,
      data.class_probabilities.MEDIUM || 0,
      data.class_probabilities.HIGH || 0,
    ];
    probChart.data.datasets[0].data = probs;
    probChart.update();
  }

  if (input) {
    const theta = parseFloat(input.theta || 0) + 1e-6;
    const alphaRatio = input.alpha ? parseFloat(input.alpha) / theta : 0;
    const betaRatio = input.beta ? parseFloat(input.beta) / theta : 0;
    ratioAlphaEl.textContent = alphaRatio.toFixed(2);
    ratioBetaEl.textContent = betaRatio.toFixed(2);
  }

  lastRunEl.textContent = new Date().toLocaleTimeString();
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const mode = getFormMode();
  const formData = new FormData(form);

  try {
    let response;
    let payload;
    if (mode === "file") {
      response = await fetch("/predict", {
        method: "POST",
        body: formData,
      });
    } else {
      payload = buildPayload(formData);
      response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    }

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Prediction failed");
    }
    updateResults(data, payload);
    loadHistory();
  } catch (err) {
    predictionEl.textContent = "Error";
    confidenceEl.textContent = err.message;
  }
});

const modeInputs = document.querySelectorAll("input[name='inputMode']");
modeInputs.forEach((input) => input.addEventListener("change", updateMode));

const tabButtons = document.querySelectorAll(".tab-button");
const tabContents = document.querySelectorAll(".tab-content");
if (tabButtons.length) {
  tabButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const tab = button.getAttribute("data-tab");
      tabButtons.forEach((btn) => btn.classList.remove("active"));
      tabContents.forEach((content) => content.classList.remove("active"));
      button.classList.add("active");
      const target = document.getElementById(`tab-${tab}`);
      if (target) target.classList.add("active");
      if (tab === "history") {
        loadHistory();
      }
    });
  });
}

updateMode();
checkHealth();
loadModelInfo();
loadHistory();
