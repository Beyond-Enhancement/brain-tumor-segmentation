// Review picture of one segmentation run (batch mode): for each model the axial slice with the most
// enhancing tumor (or tumor core, or any label), on up to two sequences, without and with the label
// outlines. Drawn in the worker; holds image pixels and the study's output name, no DICOM header data.

const W = 270, GAP = 6, HEAD = 40, BAR = 34;

// slice k with the largest area of the given labels; null when there are none
function bestSlice(seg, dims, lut) {
  const n = dims[0] * dims[1]; let best = null, area = 0;
  for (let k = 0; k < dims[2]; k++) { let a = 0; for (let v = k * n, e = v + n; v < e; v++) a += lut[seg[v]]; if (a > area) { area = a; best = k; } }
  return best;
}
function boxOf(mask, dims) {
  const [nx, ny, nz] = dims; let x0 = nx, x1 = -1, y0 = ny, y1 = -1, z0 = nz, z1 = -1;
  for (let v = 0, k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++, v++) if (mask[v]) { if (i < x0) x0 = i; if (i > x1) x1 = i; if (j < y0) y0 = j; if (j > y1) y1 = j; if (k < z0) z0 = k; if (k > z1) z1 = k; }
  return x1 < 0 ? [0, nx - 1, 0, ny - 1, 0, nz - 1] : [x0, x1, y0, y1, z0, z1];
}
// display window: 1st to 99.7th percentile of the nonzero voxels inside the box
function windowOf(d, mask) {
  const s = []; const step = Math.max(1, Math.floor(d.length / 400000));
  for (let v = 0; v < d.length; v += step) if (d[v] > 0 && (!mask || mask[v])) s.push(d[v]);
  s.sort((a, b) => a - b);
  return s.length ? [s[Math.floor(0.01 * (s.length - 1))], s[Math.floor(0.997 * (s.length - 1))]] : [0, 1];
}

// dims, affine, spacing: the grid (patient's right to left, posterior to anterior, up); images: { role: Float32Array };
// models: [{ name, seg, labels: [{ value, name, color }], pick: [[values], ...], roles, text }], pick: label
// sets tried in turn for the slice shown. Returns the PNG's bytes.
export async function reviewPicture({ dims, affine, spacing, images, brain, useBrain, title, models, colors }) {
  const [nx, ny] = dims;
  const rows = models.map(m => {
    const lut = l => { const t = new Uint8Array(256); for (const x of l) t[x] = 1; return t; };
    let k = null; for (const p of m.pick) { k = bestSlice(m.seg, dims, lut(p)); if (k != null) break; }
    return { ...m, k };
  });
  const box = useBrain ? boxOf(brain, dims) : [0, nx - 1, 0, ny - 1, 0, dims[2] - 1];
  const mx = Math.ceil(8 / spacing[0]), my = Math.ceil(8 / spacing[1]);
  const x0 = Math.max(0, box[0] - mx), x1 = Math.min(nx - 1, box[1] + mx), y0 = Math.max(0, box[2] - my), y1 = Math.min(ny - 1, box[3] + my);
  const w = x1 - x0 + 1, h = y1 - y0 + 1, H = Math.round(W * (h * spacing[1]) / (w * spacing[0]));
  const cols = Math.max(...rows.map(r => r.roles.length)) * 2;
  const cv = new OffscreenCanvas(cols * W + (cols + 1) * GAP, HEAD + rows.length * (H + BAR + GAP));
  const c = cv.getContext('2d');
  c.fillStyle = '#0f1115'; c.fillRect(0, 0, cv.width, cv.height);
  const fit = (t, max) => { if (c.measureText(t).width <= max) return t; while (t.length > 4 && c.measureText(t + '...').width > max) t = t.slice(0, -1); return t + '...'; };
  c.fillStyle = '#e7e9ee'; c.font = '600 17px sans-serif'; c.textBaseline = 'middle';
  c.fillText(fit(title, cv.width - 2 * GAP - 250), GAP + 2, HEAD / 2);
  c.fillStyle = '#9aa1ad'; c.font = '12px sans-serif'; c.textAlign = 'right';
  c.fillText('Automatic segmentation: review needed', cv.width - GAP - 2, HEAD / 2); c.textAlign = 'left';
  // text over the image: with a dark edge, readable on bright tissue too
  const over = (t, x, y) => { c.lineWidth = 3; c.lineJoin = 'round'; c.strokeStyle = 'rgba(0, 0, 0, 0.8)'; c.strokeText(t, x, y); c.fillText(t, x, y); };
  const win = {}, tmp = new OffscreenCanvas(w, h), tc = tmp.getContext('2d');
  rows.forEach((m, ri) => {
    const top = HEAD + ri * (H + BAR + GAP), k = m.k ?? Math.round((box[4] + box[5]) / 2), off = k * nx * ny;
    m.roles.forEach((r, ci) => {
      const d = images[r]; const [lo, hi] = win[r] = win[r] || windowOf(d, useBrain ? brain : null);
      const im = tc.createImageData(w, h);
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
        // rows run from anterior (top) to posterior; the grid's x runs from the patient's right
        const v = Math.max(0, Math.min(255, 255 * (d[off + (y1 - j) * nx + x0 + i] - lo) / (hi - lo || 1))), o = 4 * (j * w + i);
        im.data[o] = im.data[o + 1] = im.data[o + 2] = v; im.data[o + 3] = 255;
      }
      tc.putImageData(im, 0, 0);
      for (const withLabels of [false, true]) {
        const px = GAP + (2 * ci + (withLabels ? 1 : 0)) * (W + GAP);
        c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
        c.drawImage(tmp, px, top, W, H);
        if (withLabels && m.k != null) {
          const lab = (x, y) => (x < 0 || y < 0 || x >= W || y >= H ? 0 : m.seg[off + (y1 - Math.min(h - 1, Math.floor(y * h / H))) * nx + x0 + Math.min(w - 1, Math.floor(x * w / W))]);
          for (const l of m.labels) {
            c.fillStyle = 'rgb(' + (l.color || colors[l.value] || [200, 200, 200]).join(',') + ')';
            for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (lab(x, y) === l.value && (lab(x - 1, y) !== l.value || lab(x + 1, y) !== l.value || lab(x, y - 1) !== l.value || lab(x, y + 1) !== l.value)) c.fillRect(px + x - 0.25, top + y - 0.25, 1.5, 1.5);
          }
        }
        c.fillStyle = '#cfd3db'; c.font = '600 12px sans-serif'; over(r + (withLabels ? ' + labels' : ''), px + 6, top + 11);
        over('R', px + 6, top + H / 2);
      }
    });
    c.fillStyle = '#e7e9ee'; c.font = '12.5px sans-serif';
    const z = affine[10] * k + affine[11];
    c.fillText(fit(m.name + ': ' + m.text + (m.k == null ? '. Nothing found; middle of the brain shown.' : '. Axial slice at z ' + z.toFixed(0) + ' mm.'), cv.width - 2 * GAP), GAP + 2, top + H + 12);
    if (m.k != null) {
      let x = GAP + 2; c.font = '11.5px sans-serif';
      for (const l of m.labels) { c.fillStyle = 'rgb(' + (l.color || colors[l.value] || [200, 200, 200]).join(',') + ')'; c.fillRect(x, top + H + 22, 9, 9); c.fillStyle = '#9aa1ad'; c.fillText(l.name, x + 13, top + H + 27); x += 13 + c.measureText(l.name).width + 16; }
    }
  });
  return new Uint8Array(await (await cv.convertToBlob({ type: 'image/png' })).arrayBuffer());
}
