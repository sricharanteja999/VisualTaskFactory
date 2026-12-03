import {
  Camera,
  CameraOff,
  CheckCircle2,
  Eye,
  FileCheck2,
  ImagePlus,
  Loader2,
  Ruler,
  Scan,
  ShieldCheck,
  Sliders,
  Sparkles,
  Upload,
  Video,
  XCircle,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import streetSampleImg from '../assets/images/open_vision_street_scene_1796036535148.jpg';
import warehouseSampleImg from '../assets/images/open_vision_warehouse_aisle_1796036535510.jpg';
import workspaceSampleImg from '../assets/images/open_vision_workspace_desk_1796036536005.jpg';
import {
  detectObjectsLocallyOffline,
  loadLocalCocoSsd,
  type OfflineClientDetection,
} from '../utils/offlineVision';
import type {
  ModelOption,
  OpenVisionCategoryGroup,
  OpenVisionDetection,
  OpenVisionDetectionResult,
  RealImageReviewStatus,
  RealImageUploadRecord,
  VisualTask,
} from '../types/benchmark';

interface OpenVisionStudioProps {
  tasks: VisualTask[];
  models: ModelOption[];
  onRefreshCorpus: () => Promise<void>;
  onCvDatasetUpdated?: () => void;
}

interface PresetScene {
  id: string;
  label: string;
  subtitle: string;
  defaultClasses: string;
  defaultRefWidth: string;
  src: string;
  filename: string;
}

const PRESET_SCENES: PresetScene[] = [
  {
    id: 'factory_iso',
    label: 'Factory Isometric',
    subtitle: 'Forklifts, racks, boxes & empty bays',
    defaultClasses: '',
    defaultRefWidth: '24',
    src: '/assets/scenes/logi_5aa23371.jpg',
    filename: 'factory-isometric-bays.jpg',
  },
  {
    id: 'dock_plan',
    label: 'Dock Floor Plan',
    subtitle: 'Empty floor bays, forklifts & pallets',
    defaultClasses: '',
    defaultRefWidth: '18',
    src: '/assets/scenes/logi2_227e96dc.jpg',
    filename: 'factory-dock-floorplan.jpg',
  },
  {
    id: 'warehouse',
    label: 'Warehouse Aisle',
    subtitle: 'Worker, forklift, boxes & cones',
    defaultClasses: '',
    defaultRefWidth: '10',
    src: warehouseSampleImg,
    filename: 'open-vision-warehouse-logistics.jpg',
  },
  {
    id: 'street',
    label: 'Urban Crosswalk',
    subtitle: 'Pedestrians, car, cyclist & dog',
    defaultClasses: 'person, car, bicycle, dog, bus, traffic light',
    defaultRefWidth: '14',
    src: streetSampleImg,
    filename: 'open-vision-street-crosswalk.jpg',
  },
  {
    id: 'workspace',
    label: 'Studio Desk',
    subtitle: 'Laptop, monitor, mug & chair',
    defaultClasses: '',
    defaultRefWidth: '2.2',
    src: workspaceSampleImg,
    filename: 'open-vision-workspace-desk.jpg',
  },
];

const GROUP_STYLE: Record<
  OpenVisionCategoryGroup,
  { border: string; bg: string; tag: string; text: string; dashed?: boolean; label: string }
> = {
  empty_space: {
    border: '#10B981',
    bg: 'rgba(16, 185, 129, 0.16)',
    tag: '#10B981',
    text: '#08090D',
    dashed: true,
    label: 'Empty Space',
  },
  vehicle: {
    border: '#8B5CF6',
    bg: 'rgba(139, 92, 246, 0.18)',
    tag: '#8B5CF6',
    text: '#FFFFFF',
    label: 'Vehicle',
  },
  box_cargo: {
    border: '#F59E0B',
    bg: 'rgba(245, 158, 11, 0.16)',
    tag: '#F59E0B',
    text: '#08090D',
    label: 'Boxes & Cargo',
  },
  rack_structure: {
    border: '#22D3EE',
    bg: 'rgba(34, 211, 238, 0.14)',
    tag: '#22D3EE',
    text: '#08090D',
    label: 'Rack / Roof / Dock',
  },
  person: {
    border: '#F43F5E',
    bg: 'rgba(244, 63, 94, 0.16)',
    tag: '#F43F5E',
    text: '#FFFFFF',
    label: 'Human',
  },
  animal: {
    border: '#EC4899',
    bg: 'rgba(236, 72, 153, 0.16)',
    tag: '#EC4899',
    text: '#FFFFFF',
    label: 'Dog / Animal',
  },
  safety_signage: {
    border: '#EAB308',
    bg: 'rgba(234, 179, 8, 0.14)',
    tag: '#EAB308',
    text: '#08090D',
    label: 'Safety / Sign',
  },
  object: {
    border: '#3B82F6',
    bg: 'rgba(59, 130, 246, 0.15)',
    tag: '#3B82F6',
    text: '#FFFFFF',
    label: 'Objects & Garments',
  },
};

export function OpenVisionStudio({
  tasks,
  models,
  onRefreshCorpus,
  onCvDatasetUpdated,
}: OpenVisionStudioProps) {
  const [sourceMode, setSourceMode] = useState<'image' | 'live'>('image');
  const [selectedPresetId, setSelectedPresetId] = useState<string>(PRESET_SCENES[0].id);
  const [inputPreviewUrl, setInputPreviewUrl] = useState<string>(PRESET_SCENES[0].src);
  const [inputFilename, setInputFilename] = useState<string>(PRESET_SCENES[0].filename);
  const [inputBase64, setInputBase64] = useState<string | null>(null);
  const [selectedTaskId, setSelectedTaskId] = useState<string>('');
  const [selectedModelId, setSelectedModelId] = useState<string>('gemini-4-hydrogen');

  // Detection parameters & Spatial Calibration
  const [confThreshold, setConfThreshold] = useState<number>(0.25);
  const [iouThreshold] = useState<number>(0.45);
  const [targetClassesInput, setTargetClassesInput] = useState<string>(
    PRESET_SCENES[0].defaultClasses,
  );
  const [refWidthInput, setRefWidthInput] = useState<string>(PRESET_SCENES[0].defaultRefWidth);
  const [estimateDimensions, setEstimateDimensions] = useState<boolean>(true);
  const [detectEmptySpaces, setDetectEmptySpaces] = useState<boolean>(true);
  const [showDimensionsOnBox, setShowDimensionsOnBox] = useState<boolean>(true);
  const [autoFallback, setAutoFallback] = useState<boolean>(true);
  const [saveToQueue, setSaveToQueue] = useState<boolean>(false);

  // Live Camera & Offline Neural Detector state
  const previewImgRef = useRef<HTMLImageElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [autoLiveScan, setAutoLiveScan] = useState(false);
  const [liveSnapshotUrl, setLiveSnapshotUrl] = useState<string | null>(null);
  const [localNeuralStatus, setLocalNeuralStatus] = useState<'idle' | 'loading' | 'ready' | 'unavailable'>('idle');

  const [detecting, setDetecting] = useState(false);
  const detectingRef = useRef(false);
  const [detectionResult, setDetectionResult] = useState<OpenVisionDetectionResult | null>(null);
  const [highlightedDetId, setHighlightedDetId] = useState<string | null>(null);
  const [groupFilter, setGroupFilter] = useState<'all' | OpenVisionCategoryGroup>('all');
  const [error, setError] = useState<string | null>(null);

  // Real-image curation queue
  const [reviewQueue, setReviewQueue] = useState<RealImageUploadRecord[]>([]);
  const [selectedReviewId, setSelectedReviewId] = useState<string>('');
  const [reviewerNote, setReviewerNote] = useState<string>('');
  const [savingReview, setSavingReview] = useState(false);
  const [showQueueDrawer, setShowQueueDrawer] = useState(false);
  const [savingCvTrain, setSavingCvTrain] = useState(false);
  const [cvTrainNotice, setCvTrainNotice] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedTaskId && tasks.length > 0) {
      setSelectedTaskId(tasks[0].id);
    }
  }, [tasks, selectedTaskId]);

  useEffect(() => {
    if (models.length > 0 && !models.some((m) => m.id === selectedModelId)) {
      setSelectedModelId(models[0].id);
    }
  }, [models, selectedModelId]);

  const stopCamera = useCallback(() => {
    setAutoLiveScan(false);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  }, []);

  const startCamera = useCallback(async () => {
    setCameraError(null);
    setError(null);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError('Live camera API is unavailable in this browser context. Upload an image instead.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => {});
      }
      setCameraActive(true);
      setLocalNeuralStatus('loading');
      void loadLocalCocoSsd()
        .then(() => setLocalNeuralStatus('ready'))
        .catch(() => setLocalNeuralStatus('unavailable'));
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? `Camera permission unavailable (${err.message}). Allow camera access or use Image / Sample mode.`
          : 'Unable to access live camera.',
      );
      setCameraActive(false);
    }
  }, []);

  useEffect(() => {
    if (sourceMode !== 'live') {
      stopCamera();
    }
  }, [sourceMode, stopCamera]);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  const loadReviewQueue = useCallback(async () => {
    try {
      const res = await fetch('/api/v1/reviews/queue?status=all');
      if (!res.ok) return;
      const json = await res.json();
      const items = (json.items ?? []) as RealImageUploadRecord[];
      setReviewQueue(items);
      if (items.length > 0) {
        setSelectedReviewId((prev) =>
          prev && items.some((i) => i.id === prev) ? prev : items[0].id,
        );
      }
    } catch {
      // Non-fatal
    }
  }, []);

  useEffect(() => {
    loadReviewQueue();
  }, [loadReviewQueue]);

  const urlToBase64 = async (url: string): Promise<string> => {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error('Unable to load image source');
    const blob = await resp.blob();
    return await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error('Failed to encode image bytes'));
      reader.readAsDataURL(blob);
    });
  };

  const handleSelectPreset = (scene: PresetScene) => {
    setSourceMode('image');
    setSelectedPresetId(scene.id);
    setInputPreviewUrl(scene.src);
    setInputFilename(scene.filename);
    setInputBase64(null);
    setTargetClassesInput(scene.defaultClasses);
    setRefWidthInput(scene.defaultRefWidth);
    setDetectionResult(null);
    setHighlightedDetId(null);
    setGroupFilter('all');
    setError(null);
  };

  const handleFileUpload = (file: File | undefined) => {
    if (!file) return;
    if (file.size > 6 * 1024 * 1024) {
      setError('Image exceeds maximum 6 MB limit.');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setSourceMode('image');
        setSelectedPresetId('custom');
        setInputPreviewUrl(reader.result);
        setInputFilename(file.name);
        setInputBase64(reader.result);
        setTargetClassesInput('');
        setRefWidthInput('');
        setDetectionResult(null);
        setHighlightedDetId(null);
        setGroupFilter('all');
        setError(null);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleLoadSyntheticTask = async () => {
    const task = tasks.find((t) => t.id === selectedTaskId);
    if (!task) return;
    setError(null);
    try {
      const b64 = await urlToBase64(task.imageUrl);
      setSourceMode('image');
      setSelectedPresetId('task');
      setInputPreviewUrl(task.imageUrl);
      setInputFilename(`${task.displayId.toLowerCase()}.png`);
      setInputBase64(b64);
      setTargetClassesInput('');
      setRefWidthInput('');
      setDetectionResult(null);
      setHighlightedDetId(null);
      setGroupFilter('all');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load task image');
    }
  };

  const executeDetectionRequest = useCallback(
    async (
      base64Payload: string,
      filename: string,
      forceNoQueue = false,
      clientDetections?: OfflineClientDetection[],
    ) => {
      if (detectingRef.current) return;
      detectingRef.current = true;
      setDetecting(true);
      setError(null);
      try {
        const targetClasses = targetClassesInput
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);
        const parsedRefWidth = Number(refWidthInput.trim());
        const referenceWidthMeters =
          refWidthInput.trim() && Number.isFinite(parsedRefWidth) && parsedRefWidth > 0
            ? parsedRefWidth
            : null;

        const res = await fetch('/api/v1/vision/detect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            imageBase64: base64Payload,
            filename,
            confidenceThreshold: Math.min(0.25, confThreshold),
            iouThreshold,
            targetClasses,
            referenceWidthMeters,
            estimateDimensions,
            detectEmptySpaces,
            modelId: selectedModelId,
            fallbackToLocalPolicy: autoFallback,
            saveToReviewQueue: forceNoQueue ? false : saveToQueue,
            clientDetections:
              clientDetections && clientDetections.length > 0 ? clientDetections : undefined,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Open Vision detection failed');
        setDetectionResult(data.result as OpenVisionDetectionResult);
        if (data.savedUpload) {
          setSelectedReviewId(data.savedUpload.id);
          await Promise.all([loadReviewQueue(), onRefreshCorpus()]);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Object detection failed');
      } finally {
        detectingRef.current = false;
        setDetecting(false);
      }
    },
    [
      autoFallback,
      confThreshold,
      detectEmptySpaces,
      estimateDimensions,
      iouThreshold,
      loadReviewQueue,
      onRefreshCorpus,
      refWidthInput,
      saveToQueue,
      selectedModelId,
      targetClassesInput,
    ],
  );

  const captureLiveFrameAndDetect = useCallback(async () => {
    const video = videoRef.current;
    if (!video || !cameraActive || video.videoWidth === 0 || video.videoHeight === 0) {
      return;
    }
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const frameDataUrl = canvas.toDataURL('image/jpeg', 0.88);
    setLiveSnapshotUrl(frameDataUrl);

    let clientDetections: OfflineClientDetection[] = [];
    if (
      selectedModelId === 'local-rl-visual-policy-v1' ||
      selectedModelId === 'custom-cv-trained-v1' ||
      autoFallback
    ) {
      const neural = await detectObjectsLocallyOffline(canvas, Math.min(0.22, confThreshold));
      if (neural.engineReady) {
        setLocalNeuralStatus('ready');
        clientDetections = neural.detections;
      }
    }

    await executeDetectionRequest(
      frameDataUrl,
      `live-frame-${Date.now()}.jpg`,
      true,
      clientDetections,
    );
  }, [autoFallback, cameraActive, confThreshold, executeDetectionRequest, selectedModelId]);

  useEffect(() => {
    if (!autoLiveScan || !cameraActive || sourceMode !== 'live') return;
    const timer = window.setInterval(() => {
      if (!detectingRef.current) {
        void captureLiveFrameAndDetect();
      }
    }, 1800);
    return () => window.clearInterval(timer);
  }, [autoLiveScan, cameraActive, captureLiveFrameAndDetect, sourceMode]);

  const handleRunImageDetection = async () => {
    if (sourceMode === 'live') {
      await captureLiveFrameAndDetect();
      return;
    }
    try {
      const base64Payload = inputBase64 ?? (await urlToBase64(inputPreviewUrl));
      if (!inputBase64) setInputBase64(base64Payload);
      setHighlightedDetId(null);
      setCvTrainNotice(null);

      let clientDetections: OfflineClientDetection[] = [];
      if (
        (selectedModelId === 'local-rl-visual-policy-v1' ||
          selectedModelId === 'custom-cv-trained-v1' ||
          autoFallback) &&
        previewImgRef.current &&
        previewImgRef.current.complete &&
        previewImgRef.current.naturalWidth > 0
      ) {
        const neural = await detectObjectsLocallyOffline(
          previewImgRef.current,
          Math.min(0.22, confThreshold),
        );
        if (neural.engineReady) {
          setLocalNeuralStatus('ready');
          clientDetections = neural.detections;
        }
      }

      await executeDetectionRequest(base64Payload, inputFilename, false, clientDetections);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to prepare image');
    }
  };

  const handleReviewAction = async (
    uploadId: string,
    action: 'HUMAN_CONFIRMED' | 'VERIFIED' | 'REJECTED',
  ) => {
    setSavingReview(true);
    setError(null);
    try {
      const endpoint =
        action === 'REJECTED'
          ? `/api/v1/reviews/${encodeURIComponent(uploadId)}/reject`
          : `/api/v1/reviews/${encodeURIComponent(uploadId)}/approve`;
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          status: action === 'REJECTED' ? undefined : action,
          note: reviewerNote.trim() || undefined,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Review update failed');
      setReviewerNote('');
      await loadReviewQueue();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save review status');
    } finally {
      setSavingReview(false);
    }
  };

  const handleSaveFrameToCvTraining = async () => {
    if (!detectionResult || thresholdDetections.length === 0) return;
    setSavingCvTrain(true);
    setCvTrainNotice(null);
    setError(null);
    try {
      const base64Payload =
        sourceMode === 'live'
          ? liveSnapshotUrl
          : inputBase64 ?? (await urlToBase64(inputPreviewUrl));
      if (!base64Payload) {
        throw new Error('Capture or load an image before adding to CV training.');
      }
      const annotations = thresholdDetections.slice(0, 16).map((det) => ({
        label: det.label,
        box_2d: [
          Math.round(det.bbox.y * 1000),
          Math.round(det.bbox.x * 1000),
          Math.round((det.bbox.y + det.bbox.height) * 1000),
          Math.round((det.bbox.x + det.bbox.width) * 1000),
        ],
        depthMeters: det.dimensions?.length ? Number(Math.max(0.8, det.dimensions.length * 1.4).toFixed(1)) : undefined,
      }));
      const res = await fetch('/api/v1/cv-dev/samples/ingest-real', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64: base64Payload,
          title:
            sourceMode === 'live'
              ? `Live Camera Capture (${annotations.length} boxes)`
              : `${inputFilename} (${annotations.length} boxes)`,
          domain: 'warehouse_automation',
          conditionTag: 'standard',
          split: 'train',
          annotations,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to add frame to CV training set');
      setCvTrainNotice(
        `Saved ${annotations.length} boxes into Real CV Training split. Retrain in Section 03 below.`,
      );
      if (onCvDatasetUpdated) onCvDatasetUpdated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to ingest frame to CV training set');
    } finally {
      setSavingCvTrain(false);
    }
  };

  // Live threshold + category group filtering
  const thresholdDetections: OpenVisionDetection[] = useMemo(() => {
    if (!detectionResult) return [];
    return detectionResult.detections.filter((d) => d.confidence >= confThreshold);
  }, [detectionResult, confThreshold]);

  const visibleDetections: OpenVisionDetection[] = useMemo(() => {
    if (groupFilter === 'all') return thresholdDetections;
    return thresholdDetections.filter((d) => d.categoryGroup === groupFilter);
  }, [groupFilter, thresholdDetections]);

  const spaceStats = useMemo(() => {
    const vehicles = thresholdDetections.filter((d) => d.categoryGroup === 'vehicle').length;
    const boxes = thresholdDetections.filter((d) => d.categoryGroup === 'box_cargo').length;
    const empty = thresholdDetections.filter(
      (d) => d.categoryGroup === 'empty_space' || d.occupancyStatus === 'empty',
    ).length;
    const racks = thresholdDetections.filter((d) => d.categoryGroup === 'rack_structure').length;
    const people = thresholdDetections.filter((d) => d.categoryGroup === 'person').length;
    const animals = thresholdDetections.filter((d) => d.categoryGroup === 'animal').length;
    const everyday = thresholdDetections.filter((d) => d.categoryGroup === 'object').length;
    return {
      total: thresholdDetections.length,
      vehicles,
      boxes,
      empty,
      racks,
      people,
      animals,
      everyday,
    };
  }, [thresholdDetections]);

  const visibleClassCounts = useMemo(() => {
    const map = new Map<
      string,
      { categoryGroup: OpenVisionCategoryGroup; count: number; maxConfidence: number }
    >();
    for (const d of visibleDetections) {
      const prev = map.get(d.label) ?? {
        categoryGroup: d.categoryGroup,
        count: 0,
        maxConfidence: 0,
      };
      map.set(d.label, {
        categoryGroup: d.categoryGroup,
        count: prev.count + 1,
        maxConfidence: Math.max(prev.maxConfidence, d.confidence),
      });
    }
    return Array.from(map.entries())
      .map(([label, s]) => ({ label, ...s }))
      .sort((a, b) => b.count - a.count || b.maxConfidence - a.maxConfidence);
  }, [visibleDetections]);

  const activeReviewItem =
    reviewQueue.find((item) => item.id === selectedReviewId) ?? reviewQueue[0] ?? null;

  const statusTone = (status: RealImageReviewStatus) => {
    if (status === 'VERIFIED' || status === 'HUMAN_CONFIRMED') return 'text-emerald-400';
    if (status === 'CANDIDATE') return 'text-[#22D3EE]';
    if (status === 'REJECTED') return 'text-rose-400';
    return 'text-amber-300';
  };

  const renderBoundingBoxOverlays = (items: OpenVisionDetection[]) => (
    <div className="absolute inset-0 pointer-events-none">
      {items.map((det) => {
        const style = GROUP_STYLE[det.categoryGroup] ?? GROUP_STYLE.object;
        const isActive = highlightedDetId === det.id;
        const isEmpty = det.categoryGroup === 'empty_space' || det.occupancyStatus === 'empty';
        const dimLabel =
          showDimensionsOnBox && det.dimensions
            ? ` · ${det.dimensions.length}×${det.dimensions.breadth}${
                det.dimensions.height > 0 ? `×${det.dimensions.height}` : ''
              }${det.dimensions.unit}`
            : '';

        return (
          <div
            key={det.id}
            onMouseEnter={() => setHighlightedDetId(det.id)}
            onMouseLeave={() => setHighlightedDetId(null)}
            style={{
              left: `${det.bbox.x * 100}%`,
              top: `${det.bbox.y * 100}%`,
              width: `${det.bbox.width * 100}%`,
              height: `${det.bbox.height * 100}%`,
              borderColor: isActive ? '#FFFFFF' : style.border,
              backgroundColor: isActive || isEmpty ? style.bg : 'transparent',
            }}
            className={`pointer-events-auto absolute border-2 transition-all cursor-crosshair ${
              style.dashed ? 'border-dashed' : 'border-solid'
            } ${isActive ? 'z-20 ring-2 ring-white/80' : 'z-10'}`}
          >
            <span
              style={{
                backgroundColor: style.tag,
                color: style.text,
              }}
              className="absolute -top-5 left-0 whitespace-nowrap rounded-t px-1.5 py-0.5 font-mono text-[10px] font-bold leading-none shadow tabular-nums"
            >
              {isEmpty ? 'EMPTY · ' : ''}
              {det.label} {det.confidence.toFixed(2)}
              {dimLabel}
            </span>
          </div>
        );
      })}
    </div>
  );

  return (
    <section id="open-vision" className="border-b border-white/[0.08] bg-[#0B0D14]/76 py-16">
      <div className="mx-auto max-w-[1400px] px-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
          <div>
            <p className="text-xs font-medium text-[#22D3EE]">
              02. Open Vision Studio · Factory, Empty-Bay &amp; Live Camera Detection
            </p>
            <h2 className="mt-2 font-display text-2xl font-bold tracking-tight text-[#F5F7FA] sm:text-3xl">
              Identify Factory &amp; Everyday Objects, Empty Bays &amp; L×B×H
            </h2>
            <p className="mt-1.5 max-w-2xl text-sm text-[#9298A5]">
              Inspect photos or Live Camera completely offline using bundled COCO-SSD + CV spatial
              fusion: roofs, loading docks, forklifts, smartphones, bottles, pens, boxes, cargo,
              clothes/garments, humans, dogs/animals, and vacant spaces with L×B×H.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 self-start lg:self-auto shrink-0">
            <div className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-[#11131A] p-1">
              <button
                type="button"
                onClick={() => setSourceMode('image')}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  sourceMode === 'image'
                    ? 'bg-[#8B5CF6] text-white'
                    : 'text-[#9298A5] hover:text-[#F5F7FA]'
                }`}
              >
                Image / Blueprint
              </button>
              <button
                type="button"
                onClick={() => {
                  setSourceMode('live');
                  void startCamera();
                }}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  sourceMode === 'live'
                    ? 'bg-[#22D3EE] text-[#08090D] font-semibold'
                    : 'text-[#9298A5] hover:text-[#F5F7FA]'
                }`}
              >
                <Video className="h-3.5 w-3.5" />
                <span>Live Camera</span>
              </button>
            </div>

            <button
              type="button"
              onClick={() => setShowQueueDrawer((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3.5 py-2 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                showQueueDrawer
                  ? 'border-[#22D3EE]/50 bg-[#22D3EE]/15 text-[#22D3EE]'
                  : 'border-white/10 bg-[#11131A] text-[#F5F7FA] hover:border-white/25'
              }`}
            >
              <FileCheck2 className="h-3.5 w-3.5" />
              <span>Curation Queue ({reviewQueue.length})</span>
            </button>
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-6 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200"
          >
            {error}
          </div>
        )}

        <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left Column: Image / Live Controls & Calibration */}
          <aside className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-4 space-y-5">
            <div className="flex items-center justify-between border-b border-white/[0.08] pb-3.5">
              <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                {sourceMode === 'live' ? 'Live Camera Controls' : 'Input Source & Calibration'}
              </h3>
              <Scan className="h-4 w-4 text-[#22D3EE]" />
            </div>

            {sourceMode === 'image' ? (
              <>
                <div>
                  <p className="text-xs font-medium text-[#9298A5]">
                    Factory &amp; Open Vision Samples
                  </p>
                  <div className="mt-2 grid grid-cols-3 gap-2">
                    {PRESET_SCENES.map((scene) => (
                      <button
                        key={scene.id}
                        type="button"
                        onClick={() => handleSelectPreset(scene)}
                        className={`overflow-hidden rounded-lg border text-left transition-colors cursor-pointer ${
                          selectedPresetId === scene.id
                            ? 'border-[#22D3EE] bg-[#22D3EE]/10'
                            : 'border-white/10 bg-[#08090D] hover:border-white/25'
                        }`}
                      >
                        <img
                          src={scene.src}
                          alt={scene.label}
                          referrerPolicy="no-referrer"
                          className="h-12 w-full object-cover"
                        />
                        <div className="p-1.5">
                          <p className="truncate text-[10px] font-semibold text-[#F5F7FA]">
                            {scene.label}
                          </p>
                        </div>
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <label className="flex flex-col items-center justify-center rounded-lg border border-dashed border-white/20 bg-[#08090D] px-4 py-3.5 text-center hover:border-[#22D3EE]/60 transition-colors cursor-pointer">
                    <Upload className="h-4 w-4 text-[#22D3EE]" />
                    <span className="mt-1 text-xs font-medium text-[#F5F7FA]">
                      Upload Factory Photo / Floor Plan
                    </span>
                    <span className="mt-0.5 text-[11px] text-[#9298A5]">
                      PNG, JPEG, WEBP · Max 6 MB
                    </span>
                    <input
                      type="file"
                      accept="image/png,image/jpeg,image/webp"
                      onChange={(e) => handleFileUpload(e.target.files?.[0])}
                      className="hidden"
                    />
                  </label>
                </div>

                <div className="border-t border-white/[0.08] pt-3.5">
                  <label htmlFor="ov-task-import" className="block text-xs font-medium text-[#9298A5]">
                    Or Inspect Synthetic Task Frame
                  </label>
                  <div className="mt-1.5 flex gap-2">
                    <select
                      id="ov-task-import"
                      value={selectedTaskId}
                      onChange={(e) => setSelectedTaskId(e.target.value)}
                      className="min-w-0 flex-1 rounded-lg border border-white/10 bg-[#08090D] px-2.5 py-2 text-xs text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                    >
                      {tasks.slice(0, 20).map((t) => (
                        <option key={t.id} value={t.id}>
                          {t.displayId} — {t.title}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      onClick={handleLoadSyntheticTask}
                      className="inline-flex items-center gap-1 rounded-lg border border-white/15 bg-[#08090D] px-3 py-2 text-xs font-medium text-[#F5F7FA] hover:border-[#22D3EE]/50 whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      <ImagePlus className="h-3.5 w-3.5 text-[#22D3EE]" />
                      <span>Load</span>
                    </button>
                  </div>
                </div>
              </>
            ) : (
              <div className="space-y-3">
                <div className="flex flex-wrap gap-2">
                  {!cameraActive ? (
                    <button
                      type="button"
                      onClick={() => void startCamera()}
                      className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-[#22D3EE] px-3 py-2.5 text-xs font-semibold text-[#08090D] hover:bg-[#06B6D4] cursor-pointer"
                    >
                      <Camera className="h-3.5 w-3.5" />
                      <span>Start Camera Stream</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={stopCamera}
                      className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-2.5 text-xs font-semibold text-rose-300 hover:bg-rose-500/25 cursor-pointer"
                    >
                      <CameraOff className="h-3.5 w-3.5" />
                      <span>Stop Camera</span>
                    </button>
                  )}
                </div>

                {cameraError && (
                  <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200">
                    {cameraError}
                  </div>
                )}

                <label className="flex items-center gap-2 rounded-lg border border-white/10 bg-[#08090D] px-3 py-2.5 text-xs text-[#F5F7FA] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoLiveScan}
                    disabled={!cameraActive}
                    onChange={(e) => setAutoLiveScan(e.target.checked)}
                    className="accent-[#22D3EE]"
                  />
                  <span>Continuous Live Scan (every 1.8s · offline neural + CV)</span>
                </label>

                <p className="font-mono text-[11px] text-[#9298A5]">
                  Local Neural Detector:{' '}
                  <span
                    className={
                      localNeuralStatus === 'ready' ? 'text-emerald-400' : 'text-[#22D3EE]'
                    }
                  >
                    {localNeuralStatus === 'ready'
                      ? 'COCO-SSD Ready (Offline)'
                      : localNeuralStatus === 'loading'
                        ? 'Loading Local Weights...'
                        : localNeuralStatus === 'unavailable'
                          ? 'Server CV Fallback Active'
                          : 'Loads Locally on Scan'}
                  </span>
                </p>
              </div>
            )}

            {/* Spatial Calibration & Detection Parameters */}
            <div className="space-y-3.5 border-t border-white/[0.08] pt-4">
              <div className="flex items-center justify-between text-xs">
                <span className="inline-flex items-center gap-1.5 font-medium text-[#F5F7FA]">
                  <Sliders className="h-3.5 w-3.5 text-[#8B5CF6]" />
                  <span>Confidence Threshold</span>
                </span>
                <span className="font-mono font-semibold text-[#22D3EE] tabular-nums">
                  {confThreshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={confThreshold}
                onChange={(e) => setConfThreshold(Number(e.target.value))}
                className="w-full accent-[#22D3EE] cursor-pointer"
              />

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label htmlFor="ov-ref-width" className="block text-[11px] font-medium text-[#9298A5]">
                    <span className="inline-flex items-center gap-1">
                      <Ruler className="h-3 w-3 text-[#22D3EE]" />
                      <span>Scene Width (m)</span>
                    </span>
                  </label>
                  <input
                    id="ov-ref-width"
                    type="number"
                    min={0.5}
                    max={500}
                    step={0.5}
                    value={refWidthInput}
                    onChange={(e) => setRefWidthInput(e.target.value)}
                    placeholder="Auto (12m)"
                    className="mt-1 w-full rounded-lg border border-white/10 bg-[#08090D] px-2.5 py-2 font-mono text-xs text-[#F5F7FA] tabular-nums focus:border-[#22D3EE] focus:outline-none"
                  />
                </div>
                <div>
                  <label htmlFor="ov-classes" className="block text-[11px] font-medium text-[#9298A5]">
                    Filter Classes (opt)
                  </label>
                  <input
                    id="ov-classes"
                    type="text"
                    value={targetClassesInput}
                    onChange={(e) => setTargetClassesInput(e.target.value)}
                    placeholder="all objects"
                    className="mt-1 w-full rounded-lg border border-white/10 bg-[#08090D] px-2.5 py-2 text-xs text-[#F5F7FA] placeholder:text-[#9298A5]/60 focus:border-[#22D3EE] focus:outline-none"
                  />
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {[
                  { label: 'Scan Everything', classes: '' },
                  {
                    label: 'Roofs & Docks',
                    classes: 'roof_structure, loading_dock, truck, forklift, box, rack, empty_bay',
                  },
                  {
                    label: 'Humans, Dogs & Items',
                    classes: 'human, dog, animal, smartphone, bottle, pen, clothes_garment, box',
                  },
                ].map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => setTargetClassesInput(preset.classes)}
                    className="rounded border border-white/10 bg-[#08090D] px-2 py-1 text-[10px] font-medium text-[#9298A5] hover:border-[#22D3EE]/50 hover:text-[#22D3EE] cursor-pointer"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>

              <div>
                <label htmlFor="ov-engine" className="block text-[11px] font-medium text-[#9298A5]">
                  Detection Engine
                </label>
                <select
                  id="ov-engine"
                  value={selectedModelId}
                  onChange={(e) => setSelectedModelId(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-white/10 bg-[#08090D] px-2.5 py-2 text-xs text-[#F5F7FA] focus:border-[#22D3EE] focus:outline-none"
                >
                  {models.length > 0 ? (
                    models.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))
                  ) : (
                    <>
                      <option value="gemini-4-hydrogen">Gemini 4 Hydrogen (Balanced)</option>
                      <option value="custom-cv-trained-v1">
                        Custom Trained CV Model (Real + Synthetic Weights)
                      </option>
                      <option value="local-rl-visual-policy-v1">
                        Local RL Visual Policy v1 (Offline CV)
                      </option>
                    </>
                  )}
                </select>
              </div>

              <div className="grid grid-cols-1 gap-1.5 text-xs text-[#9298A5]">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={detectEmptySpaces}
                    onChange={(e) => setDetectEmptySpaces(e.target.checked)}
                    className="accent-emerald-400"
                  />
                  <span>Detect empty bays, vacant rack slots &amp; floor zones</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={estimateDimensions}
                    onChange={(e) => setEstimateDimensions(e.target.checked)}
                    className="accent-[#22D3EE]"
                  />
                  <span>Estimate physical Length × Breadth × Height (m)</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showDimensionsOnBox}
                    onChange={(e) => setShowDimensionsOnBox(e.target.checked)}
                    className="accent-[#8B5CF6]"
                  />
                  <span>Show L×B×H dimensions on bounding boxes</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoFallback}
                    onChange={(e) => setAutoFallback(e.target.checked)}
                    className="accent-amber-400"
                  />
                  <span>Auto-Fallback to Local CV/RL Engine if API Key/Quota Full</span>
                </label>
                {sourceMode === 'image' && (
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={saveToQueue}
                      onChange={(e) => setSaveToQueue(e.target.checked)}
                      className="accent-[#8B5CF6]"
                    />
                    <span>Save detection &amp; grounded QA to curation queue</span>
                  </label>
                )}
              </div>

              <button
                type="button"
                disabled={detecting || (sourceMode === 'live' && !cameraActive)}
                onClick={handleRunImageDetection}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#8B5CF6] px-4 py-3 text-sm font-semibold text-white transition-colors hover:bg-[#7C3AED] disabled:opacity-60 whitespace-nowrap cursor-pointer"
              >
                {detecting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Identifying Objects &amp; Spaces...</span>
                  </>
                ) : (
                  <>
                    <Sparkles className="h-4 w-4" />
                    <span>
                      {sourceMode === 'live'
                        ? 'Capture & Identify Frame'
                        : 'Identify Everything & Measure'}
                    </span>
                  </>
                )}
              </button>
            </div>
          </aside>

          {/* Right Column: Side-by-Side Frame + Spatial Summary + LxBxH Table */}
          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-8 space-y-5">
            {/* Local CV/RL Fallback / Offline Engine Notice */}
            {detectionResult &&
              (detectionResult.fallbackTriggered ||
                detectionResult.engineMode === 'local_cv_rl_fallback') && (
                <div className="rounded-lg border border-amber-400/40 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200 flex flex-wrap items-center justify-between gap-2">
                  <span>
                    {detectionResult.fallbackTriggered
                      ? `Fallback Active (${detectionResult.fallbackReason ?? 'API_UNAVAILABLE'}): Computed offline using Local CV Pixel & Occupancy Engine (${detectionResult.modelId}).`
                      : `Local CV/RL Engine (${detectionResult.modelId}): Zero-API connected-component & empty-bay tile detector.`}
                  </span>
                  <span className="font-mono text-[11px] text-[#22D3EE]">
                    {detectionResult.engineMode ?? 'local_cv_rl_fallback'}
                  </span>
                </div>
              )}

            {/* Spatial KPI Strip */}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
              <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-3">
                <p className="text-[11px] text-[#9298A5]">Total Identified</p>
                <p className="mt-1 font-mono text-xl font-bold text-[#F5F7FA] tabular-nums">
                  {detectionResult ? spaceStats.total : '—'}
                </p>
              </div>
              <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-3">
                <p className="text-[11px] text-[#9298A5]">Vehicles</p>
                <p className="mt-1 font-mono text-xl font-bold text-[#A78BFA] tabular-nums">
                  {detectionResult ? spaceStats.vehicles : '—'}
                </p>
              </div>
              <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-3">
                <p className="text-[11px] text-[#9298A5]">Boxes &amp; Cargo</p>
                <p className="mt-1 font-mono text-xl font-bold text-amber-400 tabular-nums">
                  {detectionResult ? spaceStats.boxes : '—'}
                </p>
              </div>
              <div className="rounded-lg border border-emerald-500/30 bg-[#08090D] p-3">
                <p className="text-[11px] text-emerald-300">Empty Bays / Slots</p>
                <p className="mt-1 font-mono text-xl font-bold text-emerald-400 tabular-nums">
                  {detectionResult ? spaceStats.empty : '—'}
                </p>
              </div>
              <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-3 col-span-2 sm:col-span-1">
                <p className="text-[11px] text-[#9298A5]">Inference</p>
                <p className="mt-1 font-mono text-xl font-bold text-[#22D3EE] tabular-nums">
                  {detectionResult ? `${detectionResult.latencyMs}ms` : '—'}
                </p>
              </div>
            </div>

            {/* Side-by-Side Frame Comparison */}
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="rounded-lg border border-white/10 bg-[#08090D] p-3">
                <div className="mb-2 flex items-center justify-between font-mono text-[11px] text-[#9298A5]">
                  <span>{sourceMode === 'live' ? 'LIVE CAMERA FEED' : 'INPUT IMAGE'}</span>
                  <span>{sourceMode === 'live' ? (cameraActive ? 'Streaming' : 'Stopped') : inputFilename}</span>
                </div>
                <div className="relative overflow-hidden rounded border border-white/[0.06] bg-[#08090D]">
                  {sourceMode === 'live' ? (
                    <video
                      ref={videoRef}
                      playsInline
                      muted
                      className="block w-full h-auto min-h-[200px] bg-black object-cover"
                    />
                  ) : (
                    <img
                      ref={previewImgRef}
                      src={inputPreviewUrl}
                      alt="Open Vision input"
                      referrerPolicy="no-referrer"
                      className="block w-full h-auto"
                    />
                  )}
                </div>
              </div>

              <div className="rounded-lg border border-[#22D3EE]/35 bg-[#08090D] p-3">
                <div className="mb-2 flex items-center justify-between font-mono text-[11px] text-[#22D3EE]">
                  <span>OUTPUT (BOXES · EMPTY ZONES · L×B×H)</span>
                  <span className="tabular-nums">
                    {visibleDetections.length} shown · Conf ≥ {confThreshold.toFixed(2)}
                  </span>
                </div>
                <div className="relative overflow-hidden rounded border border-white/[0.06] bg-[#08090D]">
                  <img
                    src={sourceMode === 'live' ? liveSnapshotUrl || inputPreviewUrl : inputPreviewUrl}
                    alt="Open Vision detection output"
                    referrerPolicy="no-referrer"
                    className="block w-full h-auto"
                  />

                  {detectionResult && renderBoundingBoxOverlays(visibleDetections)}

                  {!detectionResult && !detecting && (
                    <div className="absolute inset-x-0 bottom-0 bg-[#08090D]/85 px-3 py-2 text-center text-[11px] text-[#9298A5]">
                      Click &ldquo;Identify Everything &amp; Measure&rdquo; to detect vehicles, boxes,
                      empty bays, and L×B×H dimensions.
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Category Filter Tabs + Detailed Table & Grounded QA */}
            {detectionResult && (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.08] pt-4">
                  <div className="flex flex-wrap items-center gap-1.5">
                    {(
                      [
                        { id: 'all', label: `All (${thresholdDetections.length})` },
                        { id: 'empty_space', label: `Empty Spaces (${spaceStats.empty})` },
                        { id: 'vehicle', label: `Vehicles (${spaceStats.vehicles})` },
                        { id: 'box_cargo', label: `Boxes & Cargo (${spaceStats.boxes})` },
                        { id: 'rack_structure', label: `Racks, Roofs & Docks (${spaceStats.racks})` },
                        { id: 'person', label: `Humans (${spaceStats.people})` },
                        { id: 'animal', label: `Dogs & Animals (${spaceStats.animals})` },
                        { id: 'object', label: `Phones, Bottles, Pens & Garments (${spaceStats.everyday})` },
                      ] as const
                    ).map((tab) => (
                      <button
                        key={tab.id}
                        type="button"
                        onClick={() => setGroupFilter(tab.id)}
                        className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                          groupFilter === tab.id
                            ? 'border-[#22D3EE] bg-[#22D3EE]/15 text-[#22D3EE]'
                            : 'border-white/10 bg-[#08090D] text-[#9298A5] hover:text-[#F5F7FA]'
                        }`}
                      >
                        {tab.label}
                      </button>
                    ))}
                  </div>

                  <div className="flex flex-wrap items-center gap-3">
                    {thresholdDetections.length > 0 && (
                      <button
                        type="button"
                        disabled={savingCvTrain}
                        onClick={handleSaveFrameToCvTraining}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-[#22D3EE]/50 bg-[#22D3EE]/15 px-3 py-1.5 text-xs font-semibold text-[#22D3EE] hover:bg-[#22D3EE]/25 disabled:opacity-60 whitespace-nowrap cursor-pointer"
                      >
                        {savingCvTrain ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <ImagePlus className="h-3.5 w-3.5" />
                        )}
                        <span>Save Frame + Boxes to CV Training Set</span>
                      </button>
                    )}
                    {detectionResult.spaceSummary.largestEmptySpace && (
                      <span className="font-mono text-[11px] text-emerald-400 tabular-nums">
                        Largest Empty: {detectionResult.spaceSummary.largestEmptySpace.label} (
                        {detectionResult.spaceSummary.largestEmptySpace.length}×
                        {detectionResult.spaceSummary.largestEmptySpace.breadth}
                        {detectionResult.spaceSummary.largestEmptySpace.height > 0
                          ? `×${detectionResult.spaceSummary.largestEmptySpace.height}`
                          : ''}
                        {detectionResult.spaceSummary.largestEmptySpace.unit})
                      </span>
                    )}
                  </div>
                </div>

                {cvTrainNotice && (
                  <div className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-3.5 py-2 text-xs text-emerald-200">
                    {cvTrainNotice}
                  </div>
                )}

                {/* Per-Class Tags */}
                {visibleClassCounts.length > 0 && (
                  <div className="flex flex-wrap gap-2 font-mono text-[11px]">
                    {visibleClassCounts.map((c) => {
                      const style = GROUP_STYLE[c.categoryGroup] ?? GROUP_STYLE.object;
                      return (
                        <span
                          key={c.label}
                          style={{ borderColor: style.border }}
                          className="inline-flex items-center gap-1.5 rounded border bg-[#08090D] px-2 py-1 text-[#F5F7FA] tabular-nums"
                        >
                          <span
                            style={{ backgroundColor: style.tag }}
                            className="h-2 w-2 rounded-full"
                          />
                          <span>{c.label}</span>
                          <span className="text-[#9298A5]">×{c.count}</span>
                        </span>
                      );
                    })}
                  </div>
                )}

                <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                  {/* Left: Full Detections & L x B x H Table */}
                  <div className="lg:col-span-7 max-h-64 overflow-auto rounded-lg border border-white/[0.08] bg-[#08090D]">
                    {visibleDetections.length === 0 ? (
                      <div className="p-4 text-xs text-[#9298A5]">
                        No items match the current category filter and confidence threshold.
                      </div>
                    ) : (
                      <table className="w-full text-left text-xs">
                        <thead>
                          <tr className="border-b border-white/[0.08] text-[#9298A5]">
                            <th className="px-3 py-2 font-medium">Object / Zone</th>
                            <th className="px-2 py-2 font-medium">Status</th>
                            <th className="px-2 py-2 text-right font-medium">Conf</th>
                            <th className="px-3 py-2 text-right font-medium">L × B × H (m)</th>
                            <th className="px-3 py-2 text-right font-medium">Vol / Area</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-white/[0.06]">
                          {visibleDetections.map((det) => (
                            <tr
                              key={det.id}
                              onMouseEnter={() => setHighlightedDetId(det.id)}
                              onMouseLeave={() => setHighlightedDetId(null)}
                              onClick={() => setHighlightedDetId(det.id)}
                              title={det.dimensions?.estimationBasis}
                              className={`cursor-pointer transition-colors ${
                                highlightedDetId === det.id
                                  ? 'bg-white/[0.07]'
                                  : 'hover:bg-white/[0.03]'
                              }`}
                            >
                              <td className="px-3 py-2 font-medium text-[#F5F7FA]">{det.label}</td>
                              <td
                                className={`px-2 py-2 font-mono text-[11px] uppercase ${
                                  det.occupancyStatus === 'empty'
                                    ? 'text-emerald-400 font-semibold'
                                    : det.occupancyStatus === 'occupied'
                                      ? 'text-[#22D3EE]'
                                      : 'text-[#9298A5]'
                                }`}
                              >
                                {det.occupancyStatus}
                              </td>
                              <td className="px-2 py-2 text-right font-mono text-[#F5F7FA] tabular-nums">
                                {det.confidence.toFixed(2)}
                              </td>
                              <td className="px-3 py-2 text-right font-mono text-[11px] text-[#22D3EE] tabular-nums whitespace-nowrap">
                                {det.dimensions
                                  ? `${det.dimensions.length} × ${det.dimensions.breadth} × ${det.dimensions.height}`
                                  : '—'}
                              </td>
                              <td className="px-3 py-2 text-right font-mono text-[11px] text-[#9298A5] tabular-nums whitespace-nowrap">
                                {det.dimensions
                                  ? det.dimensions.volume > 0
                                    ? `${det.dimensions.volume} m³`
                                    : `${(det.dimensions.length * det.dimensions.breadth).toFixed(1)} m²`
                                  : '—'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </div>

                  {/* Right: Scene Summary + Grounded QA */}
                  <div className="space-y-3 lg:col-span-5">
                    <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-3.5">
                      <div className="flex items-center justify-between font-mono text-[11px]">
                        <span className="text-[#22D3EE]">Scene &amp; Occupancy Summary</span>
                        {detectionResult.spaceSummary.emptySlotRatioPct !== null && (
                          <span className="text-emerald-400 tabular-nums">
                            {detectionResult.spaceSummary.emptySlotRatioPct}% Empty Ratio
                          </span>
                        )}
                      </div>
                      <p className="mt-1 text-xs leading-relaxed text-[#F5F7FA]/90">
                        {detectionResult.sceneSummary || 'No summary returned.'}
                      </p>
                    </div>

                    <div className="space-y-2 max-h-44 overflow-auto">
                      {detectionResult.groundedQuestions.map((gq, idx) => (
                        <div
                          key={idx}
                          className="rounded-lg border border-white/[0.08] bg-[#08090D] p-3 text-xs space-y-1"
                        >
                          <div className="flex items-center justify-between font-mono text-[10px] text-[#8B5CF6]">
                            <span>{gq.reasoningType}</span>
                            <span className="text-emerald-400">Verified in Scene</span>
                          </div>
                          <p className="font-medium text-[#F5F7FA]">{gq.question}</p>
                          <p className="font-mono text-[11px] text-[#22D3EE]">Answer: {gq.answer}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>

        {/* Collapsible Human Curation Queue */}
        {showQueueDrawer && (
          <div className="mt-6 rounded-xl border border-white/[0.08] bg-[#11131A] p-6">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-3.5">
              <div className="flex items-center gap-2">
                <Eye className="h-4 w-4 text-[#22D3EE]" />
                <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                  Real-Image Benchmark Curation Queue ({reviewQueue.length})
                </h3>
              </div>
              <span className="font-mono text-xs text-[#9298A5]">
                Human confirmation required before dataset inclusion
              </span>
            </div>

            {reviewQueue.length === 0 ? (
              <p className="mt-4 text-xs text-[#9298A5]">
                No saved real images in the queue yet. Enable &ldquo;Save detection &amp; grounded QA
                to curation queue&rdquo; and run detection above.
              </p>
            ) : (
              <div className="mt-4 grid grid-cols-1 gap-6 lg:grid-cols-12">
                <div className="space-y-2 lg:col-span-4 max-h-64 overflow-auto pr-1">
                  {reviewQueue.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setSelectedReviewId(item.id)}
                      className={`flex w-full items-center justify-between gap-2 rounded-lg border px-3 py-2 text-left text-xs cursor-pointer ${
                        activeReviewItem?.id === item.id
                          ? 'border-[#22D3EE]/50 bg-[#22D3EE]/10'
                          : 'border-white/[0.08] bg-[#08090D] hover:border-white/25'
                      }`}
                    >
                      <span className="truncate font-medium text-[#F5F7FA]">{item.filename}</span>
                      <span className={`font-mono text-[10px] shrink-0 ${statusTone(item.reviewStatus)}`}>
                        {item.reviewStatus}
                      </span>
                    </button>
                  ))}
                </div>

                {activeReviewItem && (
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-12 lg:col-span-8">
                    <div className="md:col-span-5 overflow-hidden rounded-lg border border-white/10 bg-[#08090D]">
                      <img
                        src={activeReviewItem.imageUrl}
                        alt={activeReviewItem.filename}
                        referrerPolicy="no-referrer"
                        className="w-full h-auto max-h-56 object-contain"
                      />
                    </div>
                    <div className="md:col-span-7 space-y-3">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-mono text-[#22D3EE]">
                          CV {activeReviewItem.cvAnalysis.quality.qualityScore}/100 ·{' '}
                          {activeReviewItem.width}×{activeReviewItem.height}
                        </span>
                        <span className={`font-mono font-semibold ${statusTone(activeReviewItem.reviewStatus)}`}>
                          {activeReviewItem.reviewStatus}
                        </span>
                      </div>

                      <div className="space-y-1.5 max-h-28 overflow-auto">
                        {activeReviewItem.candidateQuestions.map((cq) => (
                          <div
                            key={cq.id}
                            className="rounded border border-white/[0.06] bg-[#08090D] p-2 text-xs"
                          >
                            <p className="text-[#F5F7FA]">{cq.question}</p>
                            <p className="mt-0.5 font-mono text-[11px] text-[#22D3EE]">
                              Answer: {cq.candidateAnswer}
                            </p>
                          </div>
                        ))}
                      </div>

                      <div className="flex flex-wrap items-center gap-2 pt-1">
                        <input
                          type="text"
                          value={reviewerNote}
                          onChange={(e) => setReviewerNote(e.target.value)}
                          placeholder="Reviewer note..."
                          className="min-w-0 flex-1 rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#F5F7FA] focus:border-[#22D3EE] focus:outline-none"
                        />
                        <button
                          type="button"
                          disabled={savingReview}
                          onClick={() => handleReviewAction(activeReviewItem.id, 'HUMAN_CONFIRMED')}
                          className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-2 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/25 cursor-pointer"
                        >
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          <span>Confirm</span>
                        </button>
                        <button
                          type="button"
                          disabled={savingReview}
                          onClick={() => handleReviewAction(activeReviewItem.id, 'VERIFIED')}
                          className="inline-flex items-center gap-1 rounded-lg bg-[#8B5CF6] px-3 py-2 text-xs font-semibold text-white hover:bg-[#7C3AED] cursor-pointer"
                        >
                          <ShieldCheck className="h-3.5 w-3.5" />
                          <span>Verify</span>
                        </button>
                        <button
                          type="button"
                          disabled={savingReview}
                          onClick={() => handleReviewAction(activeReviewItem.id, 'REJECTED')}
                          className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs font-semibold text-rose-300 hover:bg-rose-500/25 cursor-pointer"
                        >
                          <XCircle className="h-3.5 w-3.5" />
                          <span>Reject</span>
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
