import { state, $ } from "./state.js";

// ---------------- Chart Renderer (1m/5m Candles + Strike) ----------------
export function drawChart(payload) {
  const canvas = $("priceChart");
  if (!canvas || !payload || !canvas.parentElement) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(220, Math.floor(rect.width));
  const height = Math.max(190, Math.floor(rect.height));

  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const candles = state.chartTf === "5m" ? (payload.candles_5m || []) : (payload.candles_1m || []);
  const mkt = payload.market || {};
  const st = payload.strike_state || {};
  const livePx = mkt.spot_price ?? payload.spot_price ?? 0;
  const strike = st.active_strike ?? payload.active_strike ?? null;

  if (!candles.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Đang chờ dữ liệu nến BNBUSDT...", width / 2, height / 2);
    return;
  }

  const padL = 8;
  const padR = 68;
  const padT = 14;
  const padB = 20;
  const plotW = Math.max(80, width - padL - padR);
  const plotH = Math.max(80, height - padT - padB);

  let minP = Infinity;
  let maxP = -Infinity;
  for (const c of candles) {
    if (c.low < minP) minP = c.low;
    if (c.high > maxP) maxP = c.high;
  }
  if (livePx > 0) {
    minP = Math.min(minP, livePx);
    maxP = Math.max(maxP, livePx);
  }
  if (strike && strike > 0) {
    minP = Math.min(minP, strike);
    maxP = Math.max(maxP, strike);
  }
  const span = Math.max(maxP - minP, 0.25);
  minP -= span * 0.08;
  maxP += span * 0.08;

  const yOf = (price) => padT + ((maxP - price) / (maxP - minP)) * plotH;

  // Grid lines
  ctx.strokeStyle = "rgba(255,255,255,0.05)";
  ctx.lineWidth = 1;
  ctx.font = "10px Consolas, monospace";
  ctx.fillStyle = "#64748b";
  ctx.textAlign = "left";
  for (let i = 0; i <= 4; i++) {
    const y = padT + (plotH * i) / 4;
    const pVal = maxP - ((maxP - minP) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(width - padR, y);
    ctx.stroke();
    ctx.fillText(pVal.toFixed(2), width - padR + 5, y + 3);
  }

  // Candles
  const n = candles.length;
  const slotW = plotW / Math.max(n, 1);
  const bodyW = Math.max(2.5, Math.min(13, slotW * 0.64));

  candles.forEach((c, idx) => {
    const cx = padL + idx * slotW + slotW / 2;
    const isUp = c.close >= c.open;
    const color = isUp ? "#10b981" : "#f43f5e";
    const yHigh = yOf(c.high);
    const yLow = yOf(c.low);
    const yOpen = yOf(c.open);
    const yClose = yOf(c.close);

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(cx, yHigh);
    ctx.lineTo(cx, yLow);
    ctx.stroke();

    const top = Math.min(yOpen, yClose);
    const h = Math.max(2, Math.abs(yClose - yOpen));
    ctx.fillStyle = color;
    ctx.fillRect(cx - bodyW / 2, top, bodyW, h);
  });

  // Active Strike line
  if (strike && strike > 0) {
    const sy = yOf(strike);
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = "#06b6d4";
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    ctx.moveTo(padL, sy);
    ctx.lineTo(width - padR, sy);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#083344";
    ctx.fillRect(width - padR + 2, sy - 9, padR - 4, 18);
    ctx.strokeStyle = "#06b6d4";
    ctx.strokeRect(width - padR + 2, sy - 9, padR - 4, 18);
    ctx.fillStyle = "#67e8f9";
    ctx.font = "bold 9.5px Consolas, monospace";
    ctx.fillText(strike.toFixed(2), width - padR + 4, sy + 3.5);

    ctx.fillStyle = "#67e8f9";
    ctx.font = "bold 10px sans-serif";
    ctx.fillText("STRIKE", padL + 4, Math.max(11, sy - 4));
  }

  // Live Spot line
  if (livePx > 0) {
    const ly = yOf(livePx);
    const aboveStrike = strike ? livePx >= strike : true;
    const lineColor = aboveStrike ? "#10b981" : "#f43f5e";
    ctx.save();
    ctx.setLineDash([2, 3]);
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(padL, ly);
    ctx.lineTo(width - padR, ly);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = lineColor;
    ctx.fillRect(width - padR + 2, ly - 8, padR - 4, 16);
    ctx.fillStyle = "#04060a";
    ctx.font = "bold 9.5px Consolas, monospace";
    ctx.fillText(livePx.toFixed(2), width - padR + 4, ly + 3.5);
  }
}
