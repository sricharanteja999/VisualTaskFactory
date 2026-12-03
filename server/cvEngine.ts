import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import type {
  CVAnalysisResult,
  EvidenceRegion,
  ImageQualityMetrics,
  NormalizedBBox,
  VisualCategory,
} from '../src/types/benchmark.ts';

export const CV_PIPELINE_VERSION = 'cv-forge-2.0.0';
export const MAX_UPLOAD_BYTES = 6 * 1024 * 1024; // 6 MB
export const MAX_IMAGE_DIM = 4096;

export type SupportedImageMime = 'image/png' | 'image/jpeg' | 'image/webp';

export function detectImageMagicBytes(buffer: Buffer): SupportedImageMime | null {
  if (buffer.length < 12) return null;
  // PNG: 89 50 4E 47 0D 0A 1A 0A
  if (
    buffer[0] === 0x89 &&
    buffer[1] === 0x50 &&
    buffer[2] === 0x4e &&
    buffer[3] === 0x47 &&
    buffer[4] === 0x0d &&
    buffer[5] === 0x0a &&
    buffer[6] === 0x1a &&
    buffer[7] === 0x0a
  ) {
    return 'image/png';
  }
  // JPEG: FF D8 FF
  if (buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) {
    return 'image/jpeg';
  }
  // WEBP: RIFF....WEBP
  if (
    buffer.subarray(0, 4).toString('ascii') === 'RIFF' &&
    buffer.subarray(8, 12).toString('ascii') === 'WEBP'
  ) {
    return 'image/webp';
  }
  return null;
}

export function normalizeImageToPng(rawBuffer: Buffer): {
  pngBuffer: Buffer;
  originalMime: SupportedImageMime;
} {
  if (!rawBuffer || rawBuffer.length === 0) {
    throw new Error('Uploaded image buffer is empty.');
  }
  if (rawBuffer.length > MAX_UPLOAD_BYTES) {
    throw new Error(`Image exceeds maximum allowed size (${MAX_UPLOAD_BYTES / (1024 * 1024)} MB).`);
  }
  const mime = detectImageMagicBytes(rawBuffer);
  if (!mime) {
    throw new Error('Unsupported or corrupted image file. Only valid PNG, JPEG, and WEBP magic headers are accepted.');
  }

  // Always run through ImageMagick safely for JPEG/WEBP (or re-encode untrusted PNGs with EXIF auto-orient & strip)
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'visforge-img-'));
  try {
    const ext = mime === 'image/png' ? 'png' : mime === 'image/jpeg' ? 'jpg' : 'webp';
    const inFile = path.join(tmpDir, `input.${ext}`);
    const outFile = path.join(tmpDir, 'normalized.png');
    fs.writeFileSync(inFile, rawBuffer);
    execFileSync('/usr/bin/convert', [
      inFile,
      '-auto-orient',
      '-strip',
      '-resize',
      `${MAX_IMAGE_DIM}x${MAX_IMAGE_DIM}>`,
      `PNG32:${outFile}`,
    ], { stdio: 'pipe', timeout: 10000 });
    const pngBuffer = fs.readFileSync(outFile);
    return { pngBuffer, originalMime: mime };
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

export interface DecodedRgbaImage {
  width: number;
  height: number;
  rgba: Uint8Array;
}

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

export function decodePngToRgba(pngBuffer: Buffer): DecodedRgbaImage {
  if (detectImageMagicBytes(pngBuffer) !== 'image/png') {
    throw new Error('decodePngToRgba requires a valid PNG buffer.');
  }

  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let interlace = 0;
  const idatChunks: Buffer[] = [];

  while (offset + 8 <= pngBuffer.length) {
    const length = pngBuffer.readUInt32BE(offset);
    const type = pngBuffer.subarray(offset + 4, offset + 8).toString('ascii');
    const dataStart = offset + 8;
    const dataEnd = dataStart + length;
    if (dataEnd + 4 > pngBuffer.length) break;

    if (type === 'IHDR') {
      width = pngBuffer.readUInt32BE(dataStart);
      height = pngBuffer.readUInt32BE(dataStart + 4);
      bitDepth = pngBuffer[dataStart + 8];
      colorType = pngBuffer[dataStart + 9];
      interlace = pngBuffer[dataStart + 12];
    } else if (type === 'IDAT') {
      idatChunks.push(pngBuffer.subarray(dataStart, dataEnd));
    } else if (type === 'IEND') {
      break;
    }
    offset = dataEnd + 4;
  }

  if (width <= 0 || height <= 0) {
    throw new Error('PNG missing valid IHDR dimensions.');
  }

  // Fallback via ImageMagick PNG32 if non-8-bit, indexed, or interlaced
  if (bitDepth !== 8 || interlace !== 0 || ![0, 2, 4, 6].includes(colorType)) {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'visforge-png32-'));
    try {
      const inPath = path.join(tmpDir, 'in.png');
      const outPath = path.join(tmpDir, 'out.png');
      fs.writeFileSync(inPath, pngBuffer);
      execFileSync('/usr/bin/convert', [inPath, `PNG32:${outPath}`], { stdio: 'pipe', timeout: 10000 });
      return decodePngToRgba(fs.readFileSync(outPath));
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  const channels = colorType === 6 ? 4 : colorType === 2 ? 3 : colorType === 4 ? 2 : 1;
  const bpp = channels;
  const stride = width * bpp;
  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const rgba = new Uint8Array(width * height * 4);
  const prevRow = new Uint8Array(stride);
  const currRow = new Uint8Array(stride);

  for (let y = 0; y < height; y++) {
    const rowStart = y * (stride + 1);
    const filter = raw[rowStart];

    for (let x = 0; x < stride; x++) {
      const rawVal = raw[rowStart + 1 + x];
      const left = x >= bpp ? currRow[x - bpp] : 0;
      const up = prevRow[x];
      const upLeft = x >= bpp ? prevRow[x - bpp] : 0;

      let recon = rawVal;
      if (filter === 1) recon = (rawVal + left) & 0xff;
      else if (filter === 2) recon = (rawVal + up) & 0xff;
      else if (filter === 3) recon = (rawVal + ((left + up) >> 1)) & 0xff;
      else if (filter === 4) recon = (rawVal + paethPredictor(left, up, upLeft)) & 0xff;
      currRow[x] = recon;
    }

    for (let px = 0; px < width; px++) {
      const dst = (y * width + px) * 4;
      const src = px * bpp;
      if (channels === 4) {
        rgba[dst] = currRow[src];
        rgba[dst + 1] = currRow[src + 1];
        rgba[dst + 2] = currRow[src + 2];
        rgba[dst + 3] = currRow[src + 3];
      } else if (channels === 3) {
        rgba[dst] = currRow[src];
        rgba[dst + 1] = currRow[src + 1];
        rgba[dst + 2] = currRow[src + 2];
        rgba[dst + 3] = 255;
      } else if (channels === 2) {
        rgba[dst] = currRow[src];
        rgba[dst + 1] = currRow[src];
        rgba[dst + 2] = currRow[src];
        rgba[dst + 3] = currRow[src + 1];
      } else {
        rgba[dst] = currRow[src];
        rgba[dst + 1] = currRow[src];
        rgba[dst + 2] = currRow[src];
        rgba[dst + 3] = 255;
      }
    }

    prevRow.set(currRow);
  }

  return { width, height, rgba };
}

export function computeDhash64(decoded: DecodedRgbaImage): string {
  const { width, height, rgba } = decoded;
  const cols = 9;
  const rows = 8;
  const grid = new Float64Array(cols * rows);

  for (let r = 0; r < rows; r++) {
    const sy = Math.min(height - 1, Math.floor(((r + 0.5) / rows) * height));
    for (let c = 0; c < cols; c++) {
      const sx = Math.min(width - 1, Math.floor(((c + 0.5) / cols) * width));
      const idx = (sy * width + sx) * 4;
      grid[r * cols + c] = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
    }
  }

  let bits = 0n;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < 8; c++) {
      bits <<= 1n;
      if (grid[r * cols + c] > grid[r * cols + c + 1]) {
        bits |= 1n;
      }
    }
  }
  return bits.toString(16).padStart(16, '0');
}

export function computeImageQualityMetrics(
  pngBuffer: Buffer,
  decoded: DecodedRgbaImage,
  format = 'PNG',
): ImageQualityMetrics {
  const { width, height, rgba } = decoded;
  const sha256 = crypto.createHash('sha256').update(pngBuffer).digest('hex');
  const dhash = computeDhash64(decoded);

  const luma = new Float32Array(width * height);
  let sum = 0;
  let clippedCount = 0;

  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    const y = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
    luma[i] = y;
    sum += y;
    if (y <= 3 || y >= 252) clippedCount++;
  }

  const totalPixels = width * height;
  const meanBrightness = sum / totalPixels;

  let sqDiffSum = 0;
  for (let i = 0; i < totalPixels; i++) {
    const d = luma[i] - meanBrightness;
    sqDiffSum += d * d;
  }
  const rmsContrast = Math.sqrt(sqDiffSum / totalPixels);
  const clippedRatio = clippedCount / totalPixels;

  // Compute Laplacian variance on inner pixels (stride 2 for speed & invariance)
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  for (let y = 1; y < height - 1; y += 2) {
    const rowOff = y * width;
    for (let x = 1; x < width - 1; x += 2) {
      const lap =
        luma[rowOff - width + x] +
        luma[rowOff + width + x] +
        luma[rowOff + x - 1] +
        luma[rowOff + x + 1] -
        4 * luma[rowOff + x];
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount++;
    }
  }
  const lapMean = lapCount > 0 ? lapSum / lapCount : 0;
  const blurVariance = lapCount > 0 ? Math.max(0, lapSqSum / lapCount - lapMean * lapMean) : 0;

  // Estimate background luminance from corners and detect border clipping
  const cornerLumas = [
    luma[0],
    luma[width - 1],
    luma[(height - 1) * width],
    luma[height * width - 1],
  ].sort((a, b) => a - b);
  const bgLuma = (cornerLumas[1] + cornerLumas[2]) / 2;

  let nearBgCount = 0;
  let borderForeground = 0;
  let borderTotal = 0;

  for (let i = 0; i < totalPixels; i += 4) {
    if (Math.abs(luma[i] - bgLuma) < 6) nearBgCount++;
  }
  const blankRatio = nearBgCount / Math.ceil(totalPixels / 4);

  for (let x = 0; x < width; x += 2) {
    borderTotal += 2;
    if (Math.abs(luma[x] - bgLuma) > 35) borderForeground++;
    if (Math.abs(luma[(height - 1) * width + x] - bgLuma) > 35) borderForeground++;
  }
  for (let y = 0; y < height; y += 2) {
    borderTotal += 2;
    if (Math.abs(luma[y * width] - bgLuma) > 35) borderForeground++;
    if (Math.abs(luma[y * width + (width - 1)] - bgLuma) > 35) borderForeground++;
  }
  const borderFgRatio = borderTotal > 0 ? borderForeground / borderTotal : 0;
  const borderClipDetected = borderFgRatio > 0.35;
  const smallTextRisk = width < 640 || height < 480;

  const issues: string[] = [];
  if (rmsContrast < 8) {
    issues.push(`Severe low contrast (RMS ${rmsContrast.toFixed(1)} < 8.0)`);
  } else if (rmsContrast < 15) {
    issues.push(`Low tonal contrast (RMS ${rmsContrast.toFixed(1)})`);
  }
  if (blankRatio > 0.992) {
    issues.push(`Nearly blank or uniform canvas (${(blankRatio * 100).toFixed(1)}% background)`);
  }
  if (blurVariance < 35) {
    issues.push(`High optical blur / low edge sharpness (Laplacian var ${blurVariance.toFixed(1)})`);
  }
  if (borderClipDetected) {
    issues.push(`Foreground elements touch canvas borders (${(borderFgRatio * 100).toFixed(0)}% edge density)`);
  }
  if (smallTextRisk) {
    issues.push(`Low resolution (${width}x${height}) increases small-text OCR risk`);
  }

  let qualityScore = 100;
  if (rmsContrast < 15) qualityScore -= 30;
  if (rmsContrast < 8) qualityScore -= 35;
  if (blurVariance < 35) qualityScore -= 25;
  if (blankRatio > 0.992) qualityScore -= 45;
  if (borderClipDetected) qualityScore -= 15;
  if (smallTextRisk) qualityScore -= 10;
  qualityScore = Math.max(0, Math.min(100, Math.round(qualityScore)));

  const qualityStatus: ImageQualityMetrics['qualityStatus'] =
    rmsContrast < 8 || blankRatio > 0.992 || blurVariance < 12
      ? 'REJECT'
      : issues.length > 0
        ? 'REVIEW'
        : 'PASS';

  return {
    width,
    height,
    format,
    fileSizeBytes: pngBuffer.length,
    sha256,
    dhash,
    blurVariance: Number(blurVariance.toFixed(2)),
    rmsContrast: Number(rmsContrast.toFixed(2)),
    meanBrightness: Number(meanBrightness.toFixed(2)),
    clippedRatio: Number(clippedRatio.toFixed(4)),
    blankRatio: Number(blankRatio.toFixed(4)),
    borderClipDetected,
    smallTextRisk,
    qualityScore,
    qualityStatus,
    issues,
  };
}

function rgbToHex(r: number, g: number, b: number): string {
  return `#${[r, g, b].map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('')}`;
}

export function detectPixelRegions(decoded: DecodedRgbaImage): EvidenceRegion[] {
  const { width, height, rgba } = decoded;
  const targetW = Math.min(240, width);
  const targetH = Math.max(120, Math.round((height / width) * targetW));

  // Sample background RGB from 4 corners
  const cornerIdx = [
    4 * (2 * width + 2),
    4 * (2 * width + (width - 3)),
    4 * ((height - 3) * width + 2),
    4 * ((height - 3) * width + (width - 3)),
  ];
  let bgR = 0;
  let bgG = 0;
  let bgB = 0;
  for (const ci of cornerIdx) {
    bgR += rgba[ci];
    bgG += rgba[ci + 1];
    bgB += rgba[ci + 2];
  }
  bgR /= cornerIdx.length;
  bgG /= cornerIdx.length;
  bgB /= cornerIdx.length;

  const mask = new Uint8Array(targetW * targetH);
  const gridRgb = new Uint8Array(targetW * targetH * 3);

  for (let gy = 0; gy < targetH; gy++) {
    const sy = Math.min(height - 1, Math.floor((gy / targetH) * height));
    for (let gx = 0; gx < targetW; gx++) {
      const sx = Math.min(width - 1, Math.floor((gx / targetW) * width));
      const p = (sy * width + sx) * 4;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const gOff = (gy * targetW + gx) * 3;
      gridRgb[gOff] = r;
      gridRgb[gOff + 1] = g;
      gridRgb[gOff + 2] = b;

      const dist = Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB);
      if (dist > 65) {
        mask[gy * targetW + gx] = 1;
      }
    }
  }

  const visited = new Uint8Array(targetW * targetH);
  const regions: EvidenceRegion[] = [];
  const queue = new Int32Array(targetW * targetH);

  for (let y = 0; y < targetH; y++) {
    for (let x = 0; x < targetW; x++) {
      const start = y * targetW + x;
      if (mask[start] !== 1 || visited[start] === 1) continue;

      let head = 0;
      let tail = 0;
      queue[tail++] = start;
      visited[start] = 1;

      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let area = 0;
      let rSum = 0;
      let gSum = 0;
      let bSum = 0;

      while (head < tail) {
        const cur = queue[head++];
        const cx = cur % targetW;
        const cy = (cur - cx) / targetW;
        area++;

        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        const rgbOff = cur * 3;
        rSum += gridRgb[rgbOff];
        gSum += gridRgb[rgbOff + 1];
        bSum += gridRgb[rgbOff + 2];

        const neighbors = [
          cx > 0 ? cur - 1 : -1,
          cx + 1 < targetW ? cur + 1 : -1,
          cy > 0 ? cur - targetW : -1,
          cy + 1 < targetH ? cur + targetW : -1,
        ];
        for (const n of neighbors) {
          if (n >= 0 && mask[n] === 1 && visited[n] === 0) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
      }

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      // Ignore single-pixel noise or full-frame container borders
      if (area < 14 || (bw > targetW * 0.9 && bh > targetH * 0.85)) continue;

      const normBBox: NormalizedBBox = {
        x: Number((minX / targetW).toFixed(4)),
        y: Number((minY / targetH).toFixed(4)),
        width: Number((bw / targetW).toFixed(4)),
        height: Number((bh / targetH).toFixed(4)),
      };
      const fillRatio = area / (bw * bh);
      const aspect = bw / Math.max(1, bh);
      const colorHex = rgbToHex(rSum / area, gSum / area, bSum / area);

      let kind = 'foreground_region';
      if (bh > bw * 1.4 && fillRatio > 0.65 && normBBox.height > 0.08) {
        kind = 'bar_or_column';
      } else if (normBBox.height < 0.06 && normBBox.width < 0.35 && fillRatio < 0.65) {
        kind = 'text_cluster';
      } else if (fillRatio > 0.55 && aspect > 0.7 && aspect < 1.4) {
        kind = 'shape_or_node';
      }

      regions.push({
        id: `cv-reg-${regions.length + 1}`,
        label: `CV Region ${regions.length + 1} (${kind.replace(/_/g, ' ')})`,
        source: 'cv_pixel',
        kind,
        bbox: normBBox,
        confidence: Number(Math.min(0.99, 0.62 + fillRatio * 0.35).toFixed(2)),
        colorHex,
        detail: `${area} foreground cells · fill ${(fillRatio * 100).toFixed(0)}% · avg ${colorHex}`,
      });
    }
  }

  return regions
    .sort((a, b) => b.bbox.width * b.bbox.height - a.bbox.width * a.bbox.height)
    .slice(0, 28);
}

function decodeXmlEntities(raw: string): string {
  return raw
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'");
}

function parseSvgAttr(attrs: string, name: string): string | null {
  const m = attrs.match(new RegExp(`\\b${name}="([^"]*)"`, 'i'));
  return m ? m[1] : null;
}

export function extractSvgEvidenceAndText(
  svgMarkup: string,
  width: number,
  height: number,
): {
  ocrTokens: CVAnalysisResult['ocrTokens'];
  manifestRegions: EvidenceRegion[];
} {
  const ocrTokens: CVAnalysisResult['ocrTokens'] = [];
  const manifestRegions: EvidenceRegion[] = [];

  // Extract <text x=".." y=".." font-size="..">TEXT</text>
  for (const m of svgMarkup.matchAll(/<text\b([^>]*)>([\s\S]*?)<\/text>/gi)) {
    const attrs = m[1];
    const text = decodeXmlEntities(m[2].replace(/<[^>]+>/g, '')).trim();
    if (!text) continue;
    const x = Number(parseSvgAttr(attrs, 'x') ?? 0);
    const y = Number(parseSvgAttr(attrs, 'y') ?? 0);
    const fontSize = Number(parseSvgAttr(attrs, 'font-size') ?? 14);
    const anchor = parseSvgAttr(attrs, 'text-anchor') ?? 'start';
    const approxW = Math.max(24, text.length * fontSize * 0.58);
    const approxH = Math.max(14, fontSize * 1.3);
    const leftX =
      anchor === 'middle' ? x - approxW / 2 : anchor === 'end' ? x - approxW : x;
    const topY = y - approxH * 0.8;

    const bbox: NormalizedBBox = {
      x: Number(Math.max(0, Math.min(0.98, leftX / width)).toFixed(4)),
      y: Number(Math.max(0, Math.min(0.98, topY / height)).toFixed(4)),
      width: Number(Math.min(1, approxW / width).toFixed(4)),
      height: Number(Math.min(1, approxH / height).toFixed(4)),
    };

    ocrTokens.push({
      text,
      bbox,
      confidence: 0.99,
      source: 'svg_manifest',
    });
  }

  // Extract <rect ...> excluding full-frame background panels
  let shapeIdx = 0;
  for (const m of svgMarkup.matchAll(/<rect\b([^>]*)\/?>/gi)) {
    const attrs = m[1];
    const rx = Number(parseSvgAttr(attrs, 'x') ?? 0);
    const ry = Number(parseSvgAttr(attrs, 'y') ?? 0);
    const rw = Number(parseSvgAttr(attrs, 'width') ?? 0);
    const rh = Number(parseSvgAttr(attrs, 'height') ?? 0);
    const fill = parseSvgAttr(attrs, 'fill') ?? undefined;
    if (rw <= 4 || rh <= 4 || rw > width * 0.85 || rh > height * 0.85) continue;
    shapeIdx++;
    manifestRegions.push({
      id: `svg-rect-${shapeIdx}`,
      label: `Rect #${shapeIdx}`,
      source: 'svg_manifest',
      kind: rh > rw * 1.2 ? 'chart_bar' : 'panel_or_node',
      bbox: {
        x: Number(Math.max(0, rx / width).toFixed(4)),
        y: Number(Math.max(0, ry / height).toFixed(4)),
        width: Number(Math.min(1, rw / width).toFixed(4)),
        height: Number(Math.min(1, rh / height).toFixed(4)),
      },
      confidence: 1,
      colorHex: fill,
      detail: `${Math.round(rw)}×${Math.round(rh)}px rendered element`,
    });
  }

  // Extract <circle ...>
  for (const m of svgMarkup.matchAll(/<circle\b([^>]*)\/?>/gi)) {
    const attrs = m[1];
    const cx = Number(parseSvgAttr(attrs, 'cx') ?? 0);
    const cy = Number(parseSvgAttr(attrs, 'cy') ?? 0);
    const r = Number(parseSvgAttr(attrs, 'r') ?? 0);
    const fill = parseSvgAttr(attrs, 'fill') ?? undefined;
    if (r < 6) continue; // skip background noise dots
    shapeIdx++;
    manifestRegions.push({
      id: `svg-circle-${shapeIdx}`,
      label: `Circle #${shapeIdx}`,
      source: 'svg_manifest',
      kind: 'geometric_circle',
      bbox: {
        x: Number(Math.max(0, (cx - r) / width).toFixed(4)),
        y: Number(Math.max(0, (cy - r) / height).toFixed(4)),
        width: Number(Math.min(1, (2 * r) / width).toFixed(4)),
        height: Number(Math.min(1, (2 * r) / height).toFixed(4)),
      },
      confidence: 1,
      colorHex: fill,
      detail: `r=${Math.round(r)}px circle`,
    });
  }

  return {
    ocrTokens: ocrTokens.slice(0, 64),
    manifestRegions: manifestRegions.slice(0, 32),
  };
}

export function analyzeTaskWithCV(params: {
  taskId?: string;
  uploadId?: string;
  pngBuffer: Buffer;
  svgMarkup?: string;
  category?: VisualCategory;
  expectedWidth?: number;
  expectedHeight?: number;
}): CVAnalysisResult {
  const decoded = decodePngToRgba(params.pngBuffer);
  const quality = computeImageQualityMetrics(params.pngBuffer, decoded, 'PNG');
  const pixelRegions = detectPixelRegions(decoded);

  const fusionConflicts: string[] = [];
  let ocrTokens: CVAnalysisResult['ocrTokens'] = [];
  let manifestRegions: EvidenceRegion[] = [];

  if (params.svgMarkup) {
    const extracted = extractSvgEvidenceAndText(params.svgMarkup, decoded.width, decoded.height);
    ocrTokens = extracted.ocrTokens;
    manifestRegions = extracted.manifestRegions;

    if (ocrTokens.length === 0 && params.category !== 'geometric_shapes') {
      fusionConflicts.push('Zero text/OCR labels found in visual stimulus.');
    }
    if (manifestRegions.length > 0 && pixelRegions.length === 0) {
      fusionConflicts.push(
        'Render manifest contains visual primitives, but pixel-level CV detector found zero foreground contrast regions.',
      );
    }
  } else {
    // For uploaded real images without SVG manifest, promote text_cluster pixel regions as OCR candidate regions
    ocrTokens = pixelRegions
      .filter((r) => r.kind === 'text_cluster')
      .map((r, i) => ({
        text: `text-region-${i + 1}`,
        bbox: r.bbox,
        confidence: r.confidence,
        source: 'pixel_cluster' as const,
      }));
  }

  if (params.expectedWidth && decoded.width !== params.expectedWidth) {
    fusionConflicts.push(`Width mismatch: expected ${params.expectedWidth}px, actual ${decoded.width}px.`);
  }
  if (params.expectedHeight && decoded.height !== params.expectedHeight) {
    fusionConflicts.push(`Height mismatch: expected ${params.expectedHeight}px, actual ${decoded.height}px.`);
  }
  if (quality.qualityStatus === 'REJECT') {
    fusionConflicts.push(...quality.issues);
  }

  const detectedRegions = [...pixelRegions, ...manifestRegions].slice(0, 48);
  const visualSummary = [
    `Inspected ${decoded.width}×${decoded.height} PNG (${quality.fileSizeBytes} bytes, quality ${quality.qualityScore}/100 · ${quality.qualityStatus}).`,
    `Pixel CV detected ${pixelRegions.length} foreground region(s); RMS contrast ${quality.rmsContrast}, Laplacian blur var ${quality.blurVariance}.`,
    ocrTokens.length > 0 ? `Extracted ${ocrTokens.length} OCR/label anchor(s).` : 'No OCR label anchors extracted.',
    fusionConflicts.length > 0 ? `Detected ${fusionConflicts.length} CV fusion conflict(s).` : 'Zero CV fusion conflicts.',
  ].join(' ');

  return {
    analysisId: `CV-${crypto.randomUUID().slice(0, 10)}`,
    taskId: params.taskId,
    uploadId: params.uploadId,
    pipelineVersion: CV_PIPELINE_VERSION,
    quality,
    ocrTokens,
    detectedRegions,
    fusionConflicts,
    visualSummary,
    analyzedAt: new Date().toISOString(),
  };
}
