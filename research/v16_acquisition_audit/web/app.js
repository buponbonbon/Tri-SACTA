"use strict";

const byId = id => document.getElementById(id);
const elements = {
  scenario: byId("scenario"), strategy: byId("strategy"), budget: byId("budget"),
  setup: byId("setup"), start: byId("start"), pair: byId("pair"), run: byId("run"),
  export: byId("export"), error: byId("error"), status: byId("plot-status"),
  decision: byId("decision-text"), history: byId("history"), note: byId("history-note"),
  chart: byId("chart"),
};
const labels = {
  pair: "Cần thêm cặp", retain: "Giữ lịch cố định",
  switch: "Chuyển sang thích ứng", budget_exhausted: "Hết ngân sách",
};
const descriptions = {
  pair: "Hai cận vẫn nằm hai phía của ngưỡng. Ghép thêm một cặp hoặc chạy đến khi có quyết định.",
  retain: "Cận trên của lợi ích thích ứng đã thấp hơn ngưỡng thực tiễn.",
  switch: "Một lịch thu nhận thích ứng đạt mức lợi ích bảo đảm cao hơn ngưỡng.",
  budget_exhausted: "Đã sử dụng hết ngân sách ghép. Ca này vẫn cần thêm bằng chứng để quyết định.",
};
const methods = {
  lookahead: "Dự báo theo lô",
  directed: "Theo ngưỡng quyết định", frechet: "Fréchet",
  witness: "Nghiệm cực trị", uniform: "Ngẫu nhiên", minimax: "Tối ưu trường hợp xấu nhất",
};
const format = new Intl.NumberFormat("vi", { minimumFractionDigits: 3, maximumFractionDigits: 5 });
let cases = new Map();
let result = null;
let busy = false;

async function api(route, request) {
  const options = request === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  };
  const response = await fetch(route, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "Máy chủ không trả về kết quả hợp lệ.");
  return body;
}

function row(values) {
  const tr = document.createElement("tr");
  for (const value of values) {
    const td = document.createElement("td");
    td.textContent = value;
    tr.append(td);
  }
  return tr;
}

function drawChart() {
  const { width, height } = elements.chart.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  elements.chart.width = Math.round(width * dpr);
  elements.chart.height = Math.round(height * dpr);
  const ctx = elements.chart.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.font = "11px system-ui";
  const left = 54, right = width - 10, top = 15, bottom = height - 28;
  const history = result?.history ?? [];
  const target = result?.margin ?? 0;
  const values = [0, target, ...history.flatMap(h => [h.upper, h.robust])];
  const low = Math.min(...values);
  const high = Math.max(...values);
  const pad = Math.max(.001, (high - low) * .12);
  const xLimit = Math.max(1, result?.budget ?? 1);
  const x = count => left + (right - left) * count / xLimit;
  const y = value => bottom - (bottom - top) * (value - low + pad) / (high - low + 2 * pad);
  ctx.lineWidth = 1;
  ctx.fillStyle = "#536872";
  ctx.strokeStyle = "#dfe9e9";
  ctx.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const value = low - pad + (high - low + 2 * pad) * i / 4;
    const yy = y(value);
    ctx.beginPath();
    ctx.moveTo(left, yy);
    ctx.lineTo(right, yy);
    ctx.stroke();
    ctx.fillText(format.format(value), left - 7, yy + 4);
  }
  ctx.textAlign = "center";
  if (result) {
    const labels = new Set([0, Math.round(xLimit / 4), Math.round(xLimit / 2),
      Math.round(xLimit * .75), xLimit]);
    for (const tick of labels) ctx.fillText(String(tick), x(tick), bottom + 18);
  }
  if (!history.length) return;
  ctx.setLineDash([5, 5]);
  ctx.strokeStyle = "#a46515";
  ctx.beginPath();
  ctx.moveTo(left, y(target));
  ctx.lineTo(right, y(target));
  ctx.stroke();
  ctx.setLineDash([]);
  for (const [field, color] of [["upper", "#2460a4"], ["robust", "#08766b"]]) {
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = color;
    ctx.beginPath();
    history.forEach((entry, i) => {
      if (i === 0) ctx.moveTo(x(entry.used), y(entry[field]));
      else ctx.lineTo(x(entry.used), y(entry[field]));
    });
    ctx.stroke();
    const last = history.at(-1);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x(last.used), y(last[field]), 3.7, 0, Math.PI * 2);
    ctx.fill();
  }
}

function render() {
  elements.start.disabled = busy || !cases.size;
  elements.scenario.disabled = busy;
  elements.strategy.disabled = busy;
  elements.budget.disabled = busy;
  const open = result?.state === "pair";
  elements.pair.disabled = busy || !open;
  elements.run.disabled = busy || !open;
  byId("sample-button").disabled = busy;
  elements.export.disabled = !result;
  drawChart();
  if (!result) return;
  byId("sample-panel").hidden = !["retain", "switch"].includes(result.state);
  byId("sample-row").max = result.cohort_rows - 1;
  elements.status.dataset.state = result.state;
  elements.status.textContent = busy ? "Đang xử lý…" : labels[result.state];
  elements.decision.textContent = descriptions[result.state];
  byId("used").textContent = `${result.used} / ${result.budget}`;
  for (const key of ["upper", "robust", "margin"]) byId(key).textContent = format.format(result[key]);
  const paired = result.history.slice(1).reverse();
  const rows = paired.map(h => row([h.used, h.pair.context, h.pair.label + 1, h.pair.first,
    h.pair.second, `${h.compute_ms.toFixed(1)} ms`]));
  if (rows.length === 0) {
    const empty = row(["Chưa có cặp nào."]);
    empty.firstElementChild.colSpan = 6;
    rows.push(empty);
  }
  elements.history.replaceChildren(...rows);
  const check = result.verification;
  elements.note.textContent = check
    ? `${result.cohort_rows} dòng · ${check.verified ? "Đã đối chiếu với dữ liệu ghép đầy đủ" : "Đối chiếu không khớp"}`
    : `${result.cohort_rows} dòng trong ca kiểm định`;
}

async function work(callback) {
  if (busy) return;
  busy = true;
  elements.error.hidden = true;
  render();
  try {
    await callback();
  } catch (error) {
    elements.error.textContent = error.message;
    elements.error.hidden = false;
  } finally {
    busy = false;
    render();
  }
}

function setupBudget() {
  const selected = cases.get(elements.scenario.value);
  if (!selected) return;
  elements.budget.max = Math.min(300, selected.rows);
  elements.budget.value = selected.budget;
  elements.strategy.querySelector('[value="minimax"]').disabled = !selected.minimax;
  if (!selected.minimax && elements.strategy.value === "minimax") elements.strategy.value = "lookahead";
}

async function start() {
  result = await api("/api/start", {
    case: elements.scenario.value,
    strategy: elements.strategy.value,
    budget: Number(elements.budget.value),
  });
  byId("sample-row").value = 0;
  byId("sample-result").hidden = true;
}

async function advance(steps) {
  result = await api("/api/advance", { session: result.session, used: result.used, steps });
  render();
}

elements.setup.addEventListener("submit", e => {
  e.preventDefault();
  work(start);
});
elements.scenario.addEventListener("change", setupBudget);
elements.pair.addEventListener("click", () => work(() => advance(1)));
elements.run.addEventListener("click", () => work(async () => {
  while (result.state === "pair") await advance(12);
}));
byId("sample-form").addEventListener("submit", event => {
  event.preventDefault();
  work(async () => {
    const started = performance.now();
    const response = await api("/api/predict", { session: result.session, row: Number(byId("sample-row").value) });
    const calls = response.trace.map(entry => `Đọc ${entry.signal}=${entry.value}`).join(" → ");
    const trace = calls || "Dừng ở ngữ cảnh ban đầu";
    byId("sample-result").textContent = `${trace} · Nhãn dự đoán ${response.prediction + 1} · Chi phí quy ước ${format.format(response.cost)} · Yêu cầu HTTP ${(performance.now() - started).toFixed(1)} ms`;
    byId("sample-result").hidden = false;
  });
});
elements.export.addEventListener("click", () => {
  const data = { ...result };
  delete data.session;
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `tri-sacta-${data.scenario}-${data.strategy}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

new ResizeObserver(drawChart).observe(elements.chart.parentElement);
work(async () => {
  const config = await api("/api/cases");
  cases = new Map(config.cases.map(c => [c.id, c]));
  for (const c of cases.values()) elements.scenario.add(new Option(c.title, c.id));
  setupBudget();
  await start();
  const benchmark = await api("/api/benchmark");
  if (benchmark) {
    byId("benchmark-scope").textContent = `${benchmark.dataset.toUpperCase()} · giữ riêng theo người tham gia`;
    byId("comparison").replaceChildren(...Object.entries(benchmark.verification.methods).map(([method, m]) =>
      row([methods[method], m.retain + m.switch, m.undecided, m.penalized_pairs])));
    byId("benchmark").hidden = false;
  }
});
