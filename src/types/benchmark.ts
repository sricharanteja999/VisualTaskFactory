export type VisualCategory =
  | 'charts_graphs'
  | 'tables_documents'
  | 'geometric_shapes'
  | 'spatial_reasoning'
  | 'diagrams_flowcharts';

export type DifficultyLevel = 'easy' | 'medium' | 'hard' | 'expert';

export type QuestionType =
  | 'auto'
  | 'numerical_reading'
  | 'comparison'
  | 'counting'
  | 'spatial_reasoning'
  | 'diagram_flow';

export type VisualComplexity = 'low' | 'medium' | 'high';

export type DatasetVariation =
  | 'standard'
  | 'dense_labels'
  | 'noisy_grid'
  | 'rotated_occluded';

export type ImageResolution = '800x600' | '1024x768' | '1280x960';

export type ReasoningCategory =
  | 'Chart interpretation'
  | 'Numerical reading'
  | 'Object counting'
  | 'Spatial reasoning'
  | 'Visual comparison'
  | 'Diagram understanding';

export type EvaluationOutcome =
  | 'correct'
  | 'incorrect'
  | 'partially_correct'
  | 'unable_to_evaluate'
  | 'unparseable'
  | 'ambiguous'
  | 'invalid_response';

export type FailureCategory =
  | 'Numerical Reading Error'
  | 'Chart Interpretation Error'
  | 'Object Counting Error'
  | 'Spatial Reasoning Error'
  | 'Diagram Understanding Error'
  | 'Visual Comparison Error'
  | 'Resolution Sensitivity'
  | 'Complexity Sensitivity'
  | 'Response Parsing Error'
  | 'Unclassified Failure';

export type PerturbationType =
  | 'reduced_resolution'
  | 'mild_blur'
  | 'increased_noise'
  | 'contrast_shift'
  | 'brightness_shift'
  | 'color_palette_shift'
  | 'font_size_reduction'
  | 'gridline_interference'
  | 'visual_clutter'
  | 'background_variation';

export type AnalyticsScope = 'live' | 'sample' | 'all';

export type ScenarioTheme =
  | 'telemetry'
  | 'tourism'
  | 'finance'
  | 'warehouse'
  | 'blueprint'
  | 'math_clevr';

export interface TaskConfig {
  category: VisualCategory;
  scenario?: ScenarioTheme;
  difficulty: DifficultyLevel;
  count?: number;
  questionType: QuestionType;
  complexity: VisualComplexity;
  variation: DatasetVariation;
  resolution: ImageResolution;
}

export interface GroundTruth {
  answer: string;
  numericValue: number | null;
  unit?: string;
  answerType: 'numeric' | 'categorical' | 'coordinate' | 'composite';
  tolerancePct: number;
  acceptedAliases: string[];
  explanation: string;
  validationMethod: string;
  verificationStatus: 'verified' | 'failed';
}

export interface IntegrityCheckItem {
  name: string;
  passed: boolean;
  detail: string;
}

export interface VisualGroundingProof {
  valid: boolean;
  questionEvident: boolean;
  answerEvident: boolean;
  referencedQuestionTokens: string[];
  visibleSvgTokens: string[];
  missingQuestionTokens: string[];
  missingAnswerEvidence: string[];
  summary: string;
}

export interface ValidationPillarSummary {
  dataCorrectness: { passed: boolean; detail: string };
  visualCorrectness: { passed: boolean; detail: string };
  questionClarity: { passed: boolean; detail: string };
  evaluationValidity: { passed: boolean; detail: string };
}

export interface TaskIntegrity {
  sourceDataValidated: boolean;
  questionValidated: boolean;
  renderingValidated: boolean;
  groundTruthValidated: boolean;
  visualGroundingValidated?: boolean;
  questionClarityValidated?: boolean;
  evaluationValidityValidated?: boolean;
  taskIntegrityVerified: boolean;
  imageHash: string;
  renderedWidth: number;
  renderedHeight: number;
  generatorVersion: string;
  questionTemplateId: string;
  checks: IntegrityCheckItem[];
  visualGrounding?: VisualGroundingProof;
  validationPillars?: ValidationPillarSummary;
}

export interface VisualTask {
  id: string;
  displayId: string;
  seed: number;
  category: VisualCategory;
  scenario?: ScenarioTheme;
  difficulty: DifficultyLevel;
  questionType: QuestionType;
  reasoningCategory: ReasoningCategory;
  complexity: VisualComplexity;
  variation: DatasetVariation;
  resolution: ImageResolution;
  width: number;
  height: number;
  title: string;
  question: string;
  structuredData: Record<string, unknown>;
  groundTruth: GroundTruth;
  integrity: TaskIntegrity;
  parentTaskId: string | null;
  perturbationType: PerturbationType | null;
  perturbationParams: Record<string, unknown> | null;
  svgMarkup: string;
  imageUrl: string;
  isSample: boolean;
  evaluationCount?: number;
  latestOutcome?: EvaluationOutcome | null;
  createdAt: string;
}

export interface EvaluationResult {
  id: string;
  taskId: string;
  taskDisplayId?: string;
  modelProvider: string;
  modelId: string;
  exactModelIdentifier: string;
  modelLabel: string;
  modelConfig: Record<string, unknown>;
  promptVersion: string;
  modelResponse: string;
  parsedAnswer: string;
  modelReasoning: string;
  observedEvidence: string;
  outcome: EvaluationOutcome;
  score: number;
  latencyMs: number;
  reasoningCategory: ReasoningCategory;
  validationMethod: string;
  failureCategory: FailureCategory | null;
  failureAnalysis: string;
  complexityFactor: string;
  validationNote: string;
  errorInfo: string | null;
  imageHash?: string;
  executionMode?: 'live_api' | 'local_rl_policy' | 'local_rl_fallback';
  fallbackTriggered?: boolean;
  fallbackReason?: string | null;
  rlMetadata?: RLDecisionMetadata | null;
  isSample: boolean;
  createdAt: string;
  task?: VisualTask;
}

export type RLVisualAction =
  | 'structural_svg_parser'
  | 'cv_pixel_region_scan'
  | 'symbolic_path_verifier'
  | 'noise_robust_consensus';

export interface RLDecisionMetadata {
  episodeId: string;
  stateKey: string;
  selectedAction: RLVisualAction;
  qValueBefore: number;
  qValueAfter: number;
  reward: number;
  epsilon: number;
  totalEpisodes: number;
}

export interface RLPolicyQEntry {
  stateKey: string;
  actionId: RLVisualAction;
  qValue: number;
  visits: number;
  wins: number;
  winRatePct: number;
  updatedAt: string;
}

export interface RLPolicyEpisode {
  id: string;
  taskId: string;
  stateKey: string;
  actionId: RLVisualAction;
  reward: number;
  outcome: EvaluationOutcome;
  epsilon: number;
  qBefore: number;
  qAfter: number;
  createdAt: string;
}

export interface RLPolicyStats {
  policyId: string;
  algorithm: string;
  totalEpisodes: number;
  currentEpsilon: number;
  learningRate: number;
  avgReward: number;
  overallWinRatePct: number;
  distinctStates: number;
  qTable: RLPolicyQEntry[];
  actionSummary: Array<{
    actionId: RLVisualAction;
    visits: number;
    wins: number;
    winRatePct: number;
    avgQValue: number;
  }>;
  recentEpisodes: RLPolicyEpisode[];
}

export interface FailureRecord {
  id: string;
  taskId: string;
  taskDisplayId: string;
  evaluationId: string;
  modelId: string;
  modelLabel: string;
  groundTruth: string;
  modelResponse: string;
  parsedAnswer: string;
  outcome: EvaluationOutcome;
  failureCategory: FailureCategory;
  observedPatternNote: string;
  perturbationType: PerturbationType | null;
  parentTaskId: string | null;
  difficulty: DifficultyLevel;
  complexity: VisualComplexity;
  reasoningCategory: ReasoningCategory;
  isSample: boolean;
  createdAt: string;
  task?: VisualTask;
  parentTask?: VisualTask | null;
}

export interface RobustnessPair {
  id: string;
  originalTaskId: string;
  perturbedTaskId: string;
  perturbationType: PerturbationType;
  modelId: string;
  modelLabel: string;
  originalEvaluationId: string;
  perturbedEvaluationId: string;
  originalOutcome: EvaluationOutcome;
  perturbedOutcome: EvaluationOutcome;
  originalScore: number;
  perturbedScore: number;
  groundTruthPreserved: boolean;
  accuracyDelta: number;
  isSample: boolean;
  createdAt: string;
  originalTask?: VisualTask;
  perturbedTask?: VisualTask;
  originalEvaluation?: EvaluationResult;
  perturbedEvaluation?: EvaluationResult;
}

export interface RobustnessMetrics {
  scope: AnalyticsScope;
  totalPairs: number;
  originalAccuracy: number;
  perturbedAccuracy: number;
  accuracyDrop: number;
  robustnessRetention: number | null;
  byPerturbation: Array<{
    perturbationType: PerturbationType;
    label: string;
    pairs: number;
    originalAccuracy: number;
    perturbedAccuracy: number;
    failureRate: number;
    retention: number | null;
  }>;
  byResolution: Array<{
    resolution: string;
    total: number;
    accuracy: number;
  }>;
  byComplexity: Array<{
    complexity: VisualComplexity;
    total: number;
    accuracy: number;
  }>;
}

export interface ModelOption {
  id: string;
  label: string;
  provider: string;
  providerModel: string;
  description: string;
  tier: 'standard' | 'reasoning' | 'fast' | 'advanced' | 'offline_rl';
  thinkingLevel: string;
}

export interface ConfidenceInterval {
  low: number;
  high: number;
}

export interface BenchmarkAnalytics {
  scope: AnalyticsScope;
  totalTasks: number;
  liveTasks: number;
  sampleTasks: number;
  perturbedTasks: number;
  verifiedTasks: number;
  totalEvaluations: number;
  liveEvaluations: number;
  sampleEvaluations: number;
  overallAccuracy: number;
  overallCI: ConfidenceInterval;
  isPreliminary: boolean;
  correctCount: number;
  partialCount: number;
  incorrectCount: number;
  unparseableCount: number;
  unableCount: number;
  totalFailures: number;
  avgLatencyMs: number;
  robustnessRetention: number | null;
  perturbationAccuracy: number | null;
  robustnessPairCount: number;
  byCategory: Array<{
    category: VisualCategory;
    label: string;
    total: number;
    correct: number;
    accuracy: number;
    ci: ConfidenceInterval;
  }>;
  byDifficulty: Array<{
    difficulty: DifficultyLevel;
    label: string;
    total: number;
    correct: number;
    accuracy: number;
    ci: ConfidenceInterval;
  }>;
  byQuestionType: Array<{
    questionType: QuestionType;
    label: string;
    total: number;
    correct: number;
    accuracy: number;
  }>;
  byModel: Array<{
    modelId: string;
    modelLabel: string;
    total: number;
    correct: number;
    accuracy: number;
    ci: ConfidenceInterval;
    avgLatencyMs: number;
    failureRate: number;
  }>;
  failureDistribution: Array<{
    category: FailureCategory;
    count: number;
    percentage: number;
  }>;
  challengingCategories: Array<{
    reasoningCategory: ReasoningCategory;
    total: number;
    errorRate: number;
  }>;
  apiErrorCount?: number;
  invalidResponseCount?: number;
  groundTruthIntegrity?: {
    verifiedCount: number;
    totalCount: number;
    verifiedPct: number;
  };
  originalPairAccuracy?: number | null;
  robustnessDrop?: number | null;
  sharedTaskComparison?: {
    sharedTaskCount: number;
    models: Array<{
      modelId: string;
      modelLabel: string;
      total: number;
      correct: number;
      accuracy: number;
      ci: ConfidenceInterval;
    }>;
  };
}

export interface CorpusDiversityReport {
  scope: AnalyticsScope;
  totalTasks: number;
  uniqueSeeds: number;
  uniqueImageHashes: number;
  duplicateImageHashCount: number;
  duplicateQuestionCount: number;
  distinctTemplateCount: number;
  distinctCategoryCount: number;
  distinctDifficultyCount: number;
  categoryCoverage: Array<{
    category: VisualCategory;
    label: string;
    count: number;
    percentage: number;
  }>;
  difficultyCoverage: Array<{
    difficulty: DifficultyLevel;
    label: string;
    count: number;
    percentage: number;
  }>;
  templateCoverage: Array<{
    templateId: string;
    category: VisualCategory;
    reasoningCategory: ReasoningCategory;
    count: number;
  }>;
  reasoningCoverage: Array<{
    reasoningCategory: ReasoningCategory;
    count: number;
  }>;
  scenarioCoverage: Array<{
    scenario: ScenarioTheme;
    count: number;
  }>;
  duplicateTasks: Array<{
    displayId: string;
    reason: 'image_hash' | 'question_signature';
    detail: string;
  }>;
}

export interface PaginatedTasksResponse {
  tasks: VisualTask[];
  totalCount: number;
  page: number;
  pageSize: number;
  totalPages: number;
}

export interface ModelComparisonResult {
  taskIds: string[];
  modelIds: string[];
  isCompleteMatrix: boolean;
  expectedCells: number;
  completedCells: number;
  evaluations: EvaluationResult[];
  summary: Array<{
    modelId: string;
    modelLabel: string;
    evaluatedCount: number;
    totalSelectedTasks: number;
    accuracy: number;
    avgLatencyMs: number;
    failureRate: number;
    byDifficulty: Record<string, { total: number; accuracy: number }>;
    byCategory: Record<string, { total: number; accuracy: number }>;
    robustnessRetention: number | null;
  }>;
}

// ============================================================================
// Visual Task Factory: CV Intelligence, Scene Graph, Agents, Validation & Uploads
// ============================================================================

export interface NormalizedBBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface EvidenceRegion {
  id: string;
  label: string;
  source: 'cv_pixel' | 'svg_manifest' | 'ocr' | 'vlm';
  kind: string;
  bbox: NormalizedBBox;
  confidence: number;
  colorHex?: string;
  detail?: string;
}

export interface ImageQualityMetrics {
  width: number;
  height: number;
  format: string;
  fileSizeBytes: number;
  sha256: string;
  dhash: string;
  blurVariance: number;
  rmsContrast: number;
  meanBrightness: number;
  clippedRatio: number;
  blankRatio: number;
  borderClipDetected: boolean;
  smallTextRisk: boolean;
  qualityScore: number;
  qualityStatus: 'PASS' | 'REVIEW' | 'REJECT';
  issues: string[];
}

export interface CVAnalysisResult {
  analysisId: string;
  taskId?: string;
  uploadId?: string;
  pipelineVersion: string;
  quality: ImageQualityMetrics;
  ocrTokens: Array<{
    text: string;
    bbox: NormalizedBBox;
    confidence: number;
    source: 'svg_manifest' | 'pixel_cluster';
  }>;
  detectedRegions: EvidenceRegion[];
  fusionConflicts: string[];
  visualSummary: string;
  analyzedAt: string;
}

export interface SceneGraphNode {
  id: string;
  type: string;
  label: string;
  attributes: Record<string, unknown>;
  bbox?: NormalizedBBox;
}

export interface SceneGraphEdge {
  from: string;
  to: string;
  relation: string;
  weight?: number | string;
}

export interface SceneGraph {
  taskId: string;
  domain: string;
  nodes: SceneGraphNode[];
  edges: SceneGraphEdge[];
  summary: string;
}

export interface VisualTruthChainStep {
  stage: number;
  name: string;
  status: 'verified' | 'warning' | 'failed';
  summary: string;
  artifactRef: string;
}

export interface VisualTruthChain {
  taskId: string;
  displayId: string;
  steps: VisualTruthChainStep[];
  overallVerdict: 'PASS' | 'REVIEW' | 'REJECT';
}

export interface ValidationGateCheck {
  id: string;
  name: string;
  mandatory: boolean;
  status: 'PASS' | 'REVIEW' | 'REJECT';
  detail: string;
}

export interface ValidationGateReport {
  taskId: string;
  verdict: 'PASS' | 'REVIEW' | 'REJECT';
  mandatoryPassed: boolean;
  scorePct: number;
  checks: ValidationGateCheck[];
  evaluatedAt: string;
}

export type AdversarialMutationType =
  | 'remove_numerical_label'
  | 'remove_axis_title'
  | 'inject_ungrounded_question'
  | 'duplicate_category_label'
  | 'collapse_contrast'
  | 'corrupt_answer_mismatch';

export interface AdversarialTestResult {
  id: string;
  sourceTaskId: string;
  sourceDisplayId: string;
  mutationType: AdversarialMutationType;
  mutationLabel: string;
  mutatedQuestion: string;
  mutatedSvgMarkup: string;
  mutatedImageDataUrl: string;
  cvQuality: ImageQualityMetrics;
  gateReport: ValidationGateReport;
  groundingProof: VisualGroundingProof;
  caughtAsInvalid: boolean;
  createdAt: string;
}

export interface CounterfactualTwinRecord {
  id: string;
  parentTaskId: string;
  twinTaskId: string;
  variableChanged: string;
  mutationSummary: string;
  parentAnswer: string;
  twinAnswer: string;
  answerChanged: boolean;
  predictedShiftValid: boolean;
  parentTask?: VisualTask;
  twinTask?: VisualTask;
  createdAt: string;
}

export interface PromptTemplateSpec {
  id: string;
  version: string;
  name: string;
  role: string;
  systemPrompt: string;
  outputFormat: string;
}

export interface VisualInterpreterOutput {
  observedFacts: string[];
  inferredInformation: string[];
  uncertainObservations: string[];
  sceneSummary: string;
  fallbackTriggered?: boolean;
  fallbackReason?: string | null;
}

export interface BlindReviewOutput {
  verdict: 'PASS' | 'REVIEW' | 'REJECT';
  blindPredictedAnswer: string;
  agreesWithCandidate: boolean;
  questionClearAndGrounded: boolean;
  answerEvidentFromPixels: boolean;
  issues: string[];
  reasoning: string;
  fallbackTriggered?: boolean;
  fallbackReason?: string | null;
}

export interface AgentRunRecord {
  id: string;
  taskId?: string | null;
  uploadId?: string | null;
  agentName: string;
  promptId: string;
  promptVersion: string;
  modelId: string;
  status: 'completed' | 'failed';
  latencyMs: number;
  inputTokens?: number | null;
  outputTokens?: number | null;
  outputJson: Record<string, unknown>;
  errorInfo?: string | null;
  createdAt: string;
}

export interface PipelineStepLog {
  step: string;
  tool: string;
  status: 'completed' | 'warning' | 'failed';
  durationMs: number;
  summary: string;
}

export interface OrchestratorPipelineRun {
  id: string;
  taskId: string;
  displayId: string;
  status: 'completed' | 'failed';
  verdict: 'PASS' | 'REVIEW' | 'REJECT';
  totalDurationMs: number;
  steps: PipelineStepLog[];
  cvAnalysis?: CVAnalysisResult;
  sceneGraph?: SceneGraph;
  truthChain?: VisualTruthChain;
  gateReport?: ValidationGateReport;
  interpreter?: VisualInterpreterOutput;
  blindReview?: BlindReviewOutput;
  createdAt: string;
}

export type RealImageReviewStatus =
  | 'CANDIDATE'
  | 'NEEDS_REVIEW'
  | 'HUMAN_CONFIRMED'
  | 'VERIFIED'
  | 'REJECTED';

export interface CandidateQuestionProposal {
  id: string;
  question: string;
  candidateAnswer: string;
  answerType: 'numeric' | 'categorical' | 'composite' | 'text';
  reasoningType: string;
  evidenceSummary: string;
  confidence: number;
  groundedInObservedFacts: boolean;
}

export interface RealImageUploadRecord {
  id: string;
  filename: string;
  mimeType: string;
  width: number;
  height: number;
  sha256: string;
  dhash: string;
  reviewStatus: RealImageReviewStatus;
  reviewerNote: string | null;
  imageUrl: string;
  cvAnalysis: CVAnalysisResult;
  interpreterOutput: VisualInterpreterOutput | null;
  candidateQuestions: CandidateQuestionProposal[];
  createdAt: string;
  updatedAt: string;
}

export type OpenVisionCategoryGroup =
  | 'vehicle'
  | 'box_cargo'
  | 'empty_space'
  | 'rack_structure'
  | 'person'
  | 'animal'
  | 'safety_signage'
  | 'object';

export interface OpenVisionDimensions {
  length: number;
  breadth: number;
  height: number;
  unit: 'm' | 'cm';
  volume: number;
  estimationBasis: string;
}

export interface OpenVisionDetection {
  id: string;
  label: string;
  categoryGroup: OpenVisionCategoryGroup;
  occupancyStatus: 'occupied' | 'empty' | 'partial' | 'n/a';
  confidence: number;
  bbox: NormalizedBBox;
  dimensions?: OpenVisionDimensions;
}

export interface OpenVisionGroundedQA {
  question: string;
  answer: string;
  reasoningType: string;
  evidence: string;
}

export interface OpenVisionSpaceSummary {
  totalVehicles: number;
  totalBoxesAndCargo: number;
  totalEmptySpaces: number;
  totalRacksAndDocks: number;
  totalPeopleAndAnimals?: number;
  totalEverydayObjects?: number;
  emptySlotRatioPct: number | null;
  largestEmptySpace: {
    label: string;
    length: number;
    breadth: number;
    height: number;
    unit: 'm' | 'cm';
  } | null;
}

export interface OpenVisionDetectionResult {
  detectionId: string;
  filename: string;
  width: number;
  height: number;
  modelId: string;
  confidenceThreshold: number;
  nmsIouThreshold: number;
  referenceWidthMeters: number | null;
  latencyMs: number;
  fpsEquivalent: number;
  detections: OpenVisionDetection[];
  allDetectionsCount: number;
  classCounts: Array<{
    label: string;
    categoryGroup: OpenVisionCategoryGroup;
    count: number;
    maxConfidence: number;
  }>;
  spaceSummary: OpenVisionSpaceSummary;
  sceneSummary: string;
  groundedQuestions: OpenVisionGroundedQA[];
  cvQuality: ImageQualityMetrics;
  engineMode?: 'gemini_vlm' | 'local_cv_rl_fallback';
  fallbackTriggered?: boolean;
  fallbackReason?: string | null;
  analyzedAt: string;
}

// ============================================================================
// Computer Vision Development Platform (Real vs Synthetic Loop & Training)
// ============================================================================

export type CvApplicationDomain =
  | 'manufacturing_inspection'
  | 'robotic_detection'
  | 'industrial_parts'
  | 'warehouse_automation';

export type CvConditionTag =
  | 'standard'
  | 'low_light'
  | 'partial_occlusion'
  | 'viewpoint_shift'
  | 'cluttered_scene';

export type CvDatasetSplit = 'train' | 'held_out_test';
export type CvDatasetSource = 'real' | 'synthetic';
export type CvTrainingRegime = 'real_only' | 'synthetic_only' | 'combined';

export interface CvAnnotationItem {
  id: string;
  label: string;
  categoryGroup: OpenVisionCategoryGroup;
  box_2d: [number, number, number, number];
  polygon?: Array<[number, number]>;
  depthMeters?: number;
}

export interface CvDatasetSampleRecord {
  id: string;
  title: string;
  domain: CvApplicationDomain;
  sourceType: CvDatasetSource;
  split: CvDatasetSplit;
  conditionTag: CvConditionTag;
  imageUrl: string;
  width: number;
  height: number;
  annotations: CvAnnotationItem[];
  createdAt: string;
}

export interface CvEvaluationReport {
  regime: CvTrainingRegime;
  modelVersion: string;
  trainedSamplesCount: number;
  trainedRegionsCount: number;
  testSamplesCount: number;
  macroAccuracyPct: number;
  meanIoU: number;
  trainLoss: number;
  perCondition: Array<{
    condition: CvConditionTag;
    sampleCount: number;
    matchedObjects: number;
    totalObjects: number;
    accuracyPct: number;
  }>;
  perClass: Array<{
    label: string;
    support: number;
    correct: number;
    recallPct: number;
  }>;
  gapConditions: Array<{
    condition: CvConditionTag;
    accuracyPct: number;
    recommendedCount: number;
    reason: string;
  }>;
  weakClasses: Array<{
    label: string;
    recallPct: number;
    support: number;
  }>;
  sampleResults: Array<{
    sampleId: string;
    title: string;
    conditionTag: CvConditionTag;
    sourceType: CvDatasetSource;
    matchedCount: number;
    totalExpected: number;
    avgIoU: number;
    predictedLabels: string[];
    expectedLabels: string[];
  }>;
  evaluatedAt: string;
}

export interface CvAblationComparisonResult {
  realOnly: CvEvaluationReport;
  syntheticOnly: CvEvaluationReport;
  combined: CvEvaluationReport;
  syntheticGainPct: number;
  winnerRegime: CvTrainingRegime;
  comparedAt: string;
}

export interface CvTrainedModelSummary {
  id: string;
  modelId: string;
  modelLabel: string;
  activeRegime: CvTrainingRegime;
  epochs: number;
  learningRate: number;
  trainLoss: number;
  trainedSamplesCount: number;
  trainedClasses: string[];
  heldOutAccuracyPct: number;
  meanIoU: number;
  updatedAt: string;
}
