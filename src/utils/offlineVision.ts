import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';

export interface OfflineClientDetection {
  label: string;
  confidence: number;
  box_2d: [number, number, number, number];
  estimationBasis?: string;
}

let modelPromise: Promise<cocoSsd.ObjectDetection> | null = null;

function mapCocoClassToFactoryLabel(rawClass: string): string {
  const c = rawClass.trim().toLowerCase();
  if (c === 'person') return 'human';
  if (c === 'cell phone') return 'smartphone';
  if (c === 'backpack' || c === 'suitcase' || c === 'handbag') return 'cargo_bag';
  if (c === 'book') return 'cargo_box_or_manual';
  return c.replace(/\s+/g, '_');
}

export async function loadLocalCocoSsd(): Promise<cocoSsd.ObjectDetection> {
  if (!modelPromise) {
    modelPromise = (async () => {
      await tf.ready();
      return await cocoSsd.load({
        modelUrl: '/models/coco-ssd/model.json',
      });
    })().catch((err) => {
      modelPromise = null;
      throw err;
    });
  }
  return modelPromise;
}

export async function detectObjectsLocallyOffline(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  minScore = 0.22,
): Promise<{
  detections: OfflineClientDetection[];
  engineReady: boolean;
  loadError?: string;
}> {
  let width = 0;
  let height = 0;
  if (source instanceof HTMLVideoElement) {
    width = source.videoWidth;
    height = source.videoHeight;
  } else if (source instanceof HTMLImageElement) {
    width = source.naturalWidth || source.width;
    height = source.naturalHeight || source.height;
  } else {
    width = source.width;
    height = source.height;
  }

  if (width <= 0 || height <= 0) {
    return { detections: [], engineReady: false };
  }

  try {
    const model = await loadLocalCocoSsd();
    const predictions = await model.detect(source, 30, Math.max(0.15, Math.min(0.8, minScore)));

    const detections: OfflineClientDetection[] = predictions
      .filter((p) => Array.isArray(p.bbox) && p.bbox.length === 4 && p.score >= minScore)
      .map((p) => {
        const [px, py, pw, ph] = p.bbox;
        const ymin = Math.max(0, Math.min(999, Math.round((py / height) * 1000)));
        const xmin = Math.max(0, Math.min(999, Math.round((px / width) * 1000)));
        const ymax = Math.max(ymin + 1, Math.min(1000, Math.round(((py + ph) / height) * 1000)));
        const xmax = Math.max(xmin + 1, Math.min(1000, Math.round(((px + pw) / width) * 1000)));
        return {
          label: mapCocoClassToFactoryLabel(p.class),
          confidence: Number(p.score.toFixed(3)),
          box_2d: [ymin, xmin, ymax, xmax] as [number, number, number, number],
          estimationBasis: `Offline neural detector (${p.class})`,
        };
      });

    return { detections, engineReady: true };
  } catch (err) {
    return {
      detections: [],
      engineReady: false,
      loadError: err instanceof Error ? err.message : 'Offline COCO-SSD detection unavailable',
    };
  }
}
