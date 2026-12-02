// Weighted line marginals: q[c] = incoming probability that cell c is filled
// (from the perpendicular factor; 1/0 for known cells). Returns Float64Array
// of P(cell filled | line clue, q), or null when the line is impossible.
export function lineMarginals(clue, q, scratch) {
  const L = q.length;
  const k = clue.length;
  const W = L + 1;
  // Clamp soft beliefs away from 0/1 so products of up to L factors stay
  // representable; exact 0/1 (known cells) stay exact.
  const qc = scratch.qc;
  for (let i = 0; i < L; i++) {
    const v = q[i];
    qc[i] = v === 0 || v === 1 ? v : v < 0.002 ? 0.002 : v > 0.998 ? 0.998 : v;
  }
  // prefix log-products of qc, with zero counts, for block products
  const logP = scratch.logP;
  const zeros = scratch.zeros;
  for (let i = 0; i < L; i++) {
    zeros[i + 1] = zeros[i] + (qc[i] === 0 ? 1 : 0);
    logP[i + 1] = logP[i] + (qc[i] > 0 ? Math.log(qc[i]) : 0);
  }
  const blockProd = (s, e) => {
    if (zeros[e] - zeros[s] > 0) return 0;
    return Math.exp(logP[e] - logP[s]);
  };
  const f = scratch.f;
  // f[0][i] = prod_{c<i} (1-q[c])
  let acc = 1;
  for (let i = 0; i <= L; i++) {
    f[i] = acc;
    if (i < L) acc *= 1 - qc[i];
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = f[base + i - 1] * (1 - q[i - 1]);
      const s = i - len;
      if (s >= 0) {
        const bp = blockProd(s, i);
        if (bp > 0) {
          if (j === 1) v += f[s] * bp;
          else if (s >= 1) v += f[prev + s - 1] * (1 - qc[s - 1]) * bp;
        }
      }
      f[base + i] = v;
    }
  }
  const Z = f[k * W + L];
  if (!(Z > 0) || !Number.isFinite(Z)) return null;
  const W2 = L + 2;
  const b = scratch.b;
  // b[k][i] = prod_{c>=i} (1-q[c])
  acc = 1;
  for (let i = L; i >= 0; i--) {
    b[k * W2 + i] = acc;
    if (i > 0) acc *= 1 - q[i - 1];
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = (1 - qc[i]) * b[base + i + 1];
      const e = i + len;
      if (e <= L) {
        const bp = blockProd(i, e);
        if (bp > 0) {
          if (j === k - 1) v += bp * b[k * W2 + e];
          else if (e < L) v += bp * (1 - qc[e]) * b[next + e + 1];
        }
      }
      b[base + i] = v;
    }
  }
  // filled mass per cell: sum over blocks covering it
  const filled = scratch.filled;
  filled.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const bp = blockProd(s, s + len);
      if (bp === 0) continue;
      let left;
      if (j === 0) left = f[s];
      else if (s >= 1) left = f[j * W + s - 1] * (1 - qc[s - 1]);
      else continue;
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = b[k * W2 + e];
      else if (e < L) right = (1 - qc[e]) * b[(j + 1) * W2 + e + 1];
      else continue;
      const w = (left * bp * right) / Z;
      if (w === 0) continue;
      for (let c = s; c < e; c++) filled[c] += w;
    }
  }
  for (let c = 0; c < L; c++) {
    if (!(filled[c] >= 0) || filled[c] > 1) filled[c] = filled[c] > 1 ? 1 : 0;
  }
  return filled;
}

