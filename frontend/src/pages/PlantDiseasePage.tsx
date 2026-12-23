import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Clock,
  Leaf,
  Play,
  RefreshCw,
  ShieldAlert,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { DatasetComparisonCard } from '../components/DatasetComparisonCard';
import { ExportResultBar } from '../components/ExportResultBar';
import { EngineSwitch, type AnalysisEngine } from '../components/neural-knowledge/EngineSwitch';
import { NeuralKnowledgeWorkspace } from '../components/neural-knowledge/NeuralKnowledgeWorkspace';
import { PageTransition } from '../components/PageTransition';
import { PlantLocalDatasetBrowser } from '../components/PlantLocalDatasetBrowser';
import { ErrorState, LoadingState } from '../components/StatePanels';
import { StatusBadge } from '../components/StatusBadge';
import { useWorkspace } from '../contexts/WorkspaceContext';
import { useAsyncData } from '../hooks/useAsyncData';
import { apiClient, ApiClientError } from '../services/apiClient';
import type {
  ImagePredictResponse,
  LocalImagePredictResponse,
  LocalImageRecordDetail,
} from '../types/api';
import { formatBytes, formatDurationMs, formatPercent } from '../utils/formatters';
import {
  buildImageExportPayload,
  DEFAULT_SUPPORTED_PLANTS,
  formatPlantName,
  QUALIFIED_GLOBAL_THRESHOLD,
  resolveImageUncertaintyPresentation,
} from '../utils/imageUncertainty';
import { recordPrediction } from '../utils/predictionHistory';

const ALLOWED_MIME_LIST = [
  'image/jpeg',
  'image/jpg',
  'image/png',
  'image/webp',
  'image/bmp',
  'image/x-ms-bmp',
  'image/tiff',
];

const ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'];

export function PlantDiseasePage() {
  const { openMethodology } = useWorkspace();
  const schemaQuery = useAsyncData((signal) => apiClient.getModelSchema('images', signal), []);
  const examplesQuery = useAsyncData((signal) => apiClient.getImageExamples(signal), []);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const requestSeqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<ApiClientError | Error | null>(null);
  const [result, setResult] = useState<ImagePredictResponse | null>(null);
  const [inputMode, setInputMode] = useState<'upload' | 'browse'>('upload');
  const [selectedLocalDetail, setSelectedLocalDetail] = useState<LocalImageRecordDetail | null>(null);
  const [localResultMeta, setLocalResultMeta] = useState<Omit<LocalImagePredictResponse, 'prediction_response'> | null>(null);
  const [showRefs, setShowRefs] = useState(false);
  const [showScope, setShowScope] = useState(false);
  const [engine, setEngine] = useState<AnalysisEngine>('classical');

  const limits = schemaQuery.data?.extra.api_limits;
  const maxBytes = limits?.max_upload_bytes ?? 10 * 1024 * 1024;
  const allowedFormats = limits?.allowed_formats ?? ['BMP', 'JPEG', 'PNG', 'TIFF', 'WEBP'];
  const schemaPolicy = schemaQuery.data?.extra.uncertainty_policy ?? null;
  const policyInvalid = schemaPolicy?.experimental_enabled === true && !schemaPolicy.binding_valid;
  const experimentalActive = schemaPolicy?.experimental_enabled === true && schemaPolicy.policy_active;
  const supportedPlants =
    schemaPolicy?.supported_plants && schemaPolicy.supported_plants.length > 0
      ? schemaPolicy.supported_plants
      : [...DEFAULT_SUPPORTED_PLANTS];

  const cancelInFlight = () => {
    requestSeqRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    setPredicting(false);
  };

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const acceptFile = (file: File | null) => {
    cancelInFlight();
    setUploadError(null);
    setPredictError(null);
    setResult(null);
    setLocalResultMeta(null);
    if (!file) return;

    const rejectFile = (message: string) => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
      setSelectedFile(null);
      setUploadError(message);
    };

    if (file.size === 0) {
      rejectFile('The selected file is empty (0 bytes). Choose a valid leaf image.');
      return;
    }
    if (file.size > maxBytes) {
      rejectFile(
        `File exceeds the upload limit of ${formatBytes(maxBytes)} (selected: ${formatBytes(file.size)}).`,
      );
      return;
    }
    if (file.type && !ALLOWED_MIME_LIST.includes(file.type.toLowerCase())) {
      rejectFile(
        `Unsupported file type "${file.type}". Allowed formats: ${allowedFormats.join(', ')}.`,
      );
      return;
    }
    if (!file.type) {
      const dotIdx = file.name.lastIndexOf('.');
      const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : '';
      if (!ALLOWED_EXTENSIONS.includes(ext)) {
        rejectFile(
          `Unsupported file extension "${ext || '(none)'}". Allowed formats: ${allowedFormats.join(', ')}.`,
        );
        return;
      }
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleFileInput = (event: ChangeEvent<HTMLInputElement>) => {
    acceptFile(event.target.files?.[0] ?? null);
    event.target.value = '';
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setDragActive(false);
    acceptFile(event.dataTransfer.files?.[0] ?? null);
  };

  const handleClear = () => {
    cancelInFlight();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setSelectedFile(null);
    setUploadError(null);
    setPredictError(null);
    setResult(null);
    setLocalResultMeta(null);
  };

  const handlePredictLocalRecord = async (recordId: string) => {
    cancelInFlight();
    const requestId = requestSeqRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setPredicting(true);
    setPredictError(null);
    setUploadError(null);
    try {
      const localResp = await apiClient.predictLocalImage(recordId, controller.signal);
      if (requestId !== requestSeqRef.current) return;
      const response = localResp.prediction_response;
      const presentation = resolveImageUncertaintyPresentation(response, schemaPolicy);
      const exportFields = buildImageExportPayload(response, presentation);
      setResult(response);
      setLocalResultMeta({
        source: localResp.source,
        ground_truth: localResp.ground_truth,
        evaluation: localResp.evaluation,
      });
      // History stores no image bytes and never leaks diagnosis when abstained.
      recordPrediction({
        project: 'images',
        route: '/plant-disease',
        title: 'AI Plant Scanner (Local Dataset)',
        headline: presentation.abstained
          ? 'Uncertain (Abstained)'
          : presentation.sanitizedConfidence !== null
            ? formatPercent(presentation.sanitizedConfidence, 2)
            : 'Score N/A',
        detail: presentation.abstained
          ? presentation.scoreStatus === 'valid'
            ? `Below experimental threshold (${(presentation.threshold ?? QUALIFIED_GLOBAL_THRESHOLD).toFixed(2)}) — no definitive diagnosis issued`
            : 'Score unavailable or invalid — no definitive diagnosis issued'
          : `${response.prediction.plant ?? response.prediction.label} · ${response.prediction.disease ?? response.prediction.class_name ?? ''}`,
        modelName: response.model_name,
        elapsedMs: response.elapsed_ms,
        exportData: presentation.abstained
          ? {
              ...exportFields,
              data_source: localResp.source.dataset_name,
              record_id: localResp.source.record_id,
              split: localResp.source.split,
              evaluation_status: localResp.evaluation.status,
              evaluation_correct: null,
            }
          : {
              ...exportFields,
              data_source: localResp.source.dataset_name,
              record_id: localResp.source.record_id,
              split: localResp.source.split,
              dataset_ground_truth_class: localResp.ground_truth.class_name,
              evaluation_status: localResp.evaluation.status,
              evaluation_correct: localResp.evaluation.correct,
            },
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      if (requestId !== requestSeqRef.current) return;
      setPredictError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      if (requestId === requestSeqRef.current) {
        abortRef.current = null;
        setPredicting(false);
      }
    }
  };

  const handlePredict = async () => {
    if (!selectedFile) return;
    cancelInFlight();
    const requestId = requestSeqRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setPredicting(true);
    setPredictError(null);
    setUploadError(null);
    try {
      const response = await apiClient.predictImages(selectedFile, controller.signal);
      if (requestId !== requestSeqRef.current) return;
      const presentation = resolveImageUncertaintyPresentation(response, schemaPolicy);
      const exportFields = buildImageExportPayload(response, presentation);
      setResult(response);
      setLocalResultMeta(null);
      // Store only completed prediction summary locally — never image bytes.
      // When abstained under experimental uncertainty mode, never leak diagnosis/class label.
      recordPrediction({
        project: 'images',
        route: '/plant-disease',
        title: 'AI Plant Scanner',
        headline: presentation.abstained
          ? 'Uncertain (Abstained)'
          : presentation.sanitizedConfidence !== null
            ? formatPercent(presentation.sanitizedConfidence, 2)
            : 'Score N/A',
        detail: presentation.abstained
          ? presentation.scoreStatus === 'valid'
            ? `Below experimental threshold (${(presentation.threshold ?? QUALIFIED_GLOBAL_THRESHOLD).toFixed(2)}) — no definitive diagnosis issued`
            : 'Score unavailable or invalid — no definitive diagnosis issued'
          : `${response.prediction.plant ?? response.prediction.label} · ${response.prediction.disease ?? response.prediction.class_name ?? ''}`,
        modelName: response.model_name,
        elapsedMs: response.elapsed_ms,
        exportData: exportFields,
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      if (requestId !== requestSeqRef.current) return;
      setPredictError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      if (requestId === requestSeqRef.current) {
        abortRef.current = null;
        setPredicting(false);
      }
    }
  };

  if (schemaQuery.loading) {
    return <LoadingState message="Loading AI Plant Scanner workspace..." />;
  }

  if (schemaQuery.error) {
    return (
      <ErrorState
        title="Unable to load plant scanner"
        error={schemaQuery.error}
        onRetry={schemaQuery.reload}
      />
    );
  }

  if (engine === 'neural') {
    return (
      <PageTransition>
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge tone="warning">Experimental</StatusBadge>
            <StatusBadge tone="neutral">Neural embeddings + training-case evidence</StatusBadge>
          </div>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            AI Plant Scanner
          </h1>
          <p className="text-sm text-ink-secondary max-w-2xl">
            An opt-in neural analysis checked against similar training cases. It is separate from
            the classical A3 model, is not validated for field use, and is not a diagnosis or
            treatment guide.
          </p>
        </div>
        <EngineSwitch value={engine} onChange={setEngine} />
        <NeuralKnowledgeWorkspace />
      </PageTransition>
    );
  }

  const examples = examplesQuery.data?.examples ?? [];

  const presentation = result ? resolveImageUncertaintyPresentation(result, schemaPolicy) : null;
  const exportPayload: Record<string, unknown> | null =
    result && presentation ? buildImageExportPayload(result, presentation) : null;
  const confidenceDisplayText = presentation
    ? presentation.scoreStatus === 'valid' && presentation.sanitizedConfidence !== null
      ? formatPercent(presentation.sanitizedConfidence, 2)
      : presentation.scoreStatus === 'missing'
        ? 'Unavailable (null)'
        : 'Unavailable (invalid score)'
    : '';
  const exportFilenameBase =
    result && presentation
      ? presentation.abstained
        ? 'ecovision-plant-uncertain'
        : `ecovision-plant-${(result.prediction.class_name ?? 'scan').toLowerCase().replace(/[^a-z0-9]+/g, '-')}`
      : 'ecovision-plant-scan';

  return (
    <PageTransition>
      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone="gold">Lab-Trained Model</StatusBadge>
          <StatusBadge tone="neutral">38 PlantVillage classes</StatusBadge>
          {experimentalActive && (
            <span data-testid="experimental-mode-badge" className="inline-flex">
              <StatusBadge tone="warning">
                Experimental Threshold ({QUALIFIED_GLOBAL_THRESHOLD.toFixed(2)})
              </StatusBadge>
            </span>
          )}
          {policyInvalid && (
            <StatusBadge tone="danger">Policy Binding Invalid</StatusBadge>
          )}
        </div>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          AI Plant Scanner
        </h1>
        <p className="text-sm text-ink-secondary max-w-2xl">
          Upload a leaf image for instant species and disease classification using our classical
          RGB feature model. Not a field diagnosis or treatment guide.{' '}
          <button
            type="button"
            onClick={() => openMethodology('plant')}
            className="text-accent hover:underline font-medium"
          >
            Scope &amp; methodology
          </button>
        </p>
      </div>

      <EngineSwitch value={engine} onChange={setEngine} />

      {policyInvalid && (
        <div data-testid="image-policy-invalid-banner">
          <ErrorState
            title="Experimental uncertainty policy verification failed"
            error={
              schemaPolicy?.binding_errors?.length
                ? schemaPolicy.binding_errors.join(' ')
                : 'Policy binding could not be verified. Image prediction is disabled to avoid unguarded output.'
            }
          />
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3 xl:items-start">
        {/* Left: Flagship Upload & Local Dataset Browser Stage */}
        <div className="xl:col-span-2 space-y-5">
          <div className="eco-card p-5 space-y-4">
            {/* Input mode switcher */}
            <div role="tablist" aria-label="Image input source" className="flex flex-wrap gap-2 border-b border-borderline pb-3">
              <button
                type="button"
                role="tab"
                aria-selected={inputMode === 'upload'}
                onClick={() => setInputMode('upload')}
                className={
                  inputMode === 'upload'
                    ? 'eco-btn-primary py-2 px-3.5 text-xs'
                    : 'eco-btn-secondary py-2 px-3.5 text-xs'
                }
              >
                Upload Your Own Image
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={inputMode === 'browse'}
                onClick={() => setInputMode('browse')}
                className={
                  inputMode === 'browse'
                    ? 'eco-btn-primary py-2 px-3.5 text-xs'
                    : 'eco-btn-secondary py-2 px-3.5 text-xs'
                }
              >
                Browse Local Dataset
              </button>
            </div>

            {inputMode === 'browse' ? (
              <PlantLocalDatasetBrowser
                policyInvalid={policyInvalid}
                predicting={predicting}
                onPredictRecord={(recId) => void handlePredictLocalRecord(recId)}
                onBackToUpload={() => setInputMode('upload')}
                selectedRecordId={selectedLocalDetail?.record.record_id ?? null}
                onSelectionChange={(det) => {
                  setSelectedLocalDetail(det);
                  setLocalResultMeta(null);
                  setResult(null);
                  setPredictError(null);
                }}
              />
            ) : (
            <>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              className={`relative overflow-hidden rounded-2xl border-2 border-dashed transition-all duration-200 ${
                dragActive
                  ? 'border-accent bg-primary-soft'
                  : 'border-border-strong bg-subtle hover:border-primary/70'
              }`}
            >
              <input
                ref={fileInputRef}
                id="leaf-image-input"
                type="file"
                accept=".jpg,.jpeg,.png,.webp,.bmp,.tif,.tiff,image/jpeg,image/png,image/webp,image/bmp,image/tiff"
                onChange={handleFileInput}
                className="sr-only"
              />

              {!previewUrl ? (
                <div className="px-6 py-10 text-center space-y-3.5">
                  <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-primary/30 bg-primary-soft text-accent">
                    <UploadCloud className="h-6 w-6" aria-hidden="true" />
                  </div>
                  <div className="space-y-1">
                    <p className="text-base font-semibold text-ink">
                      Drop a leaf photograph here to scan
                    </p>
                    <p className="text-xs text-ink-muted">
                      {allowedFormats.join(' · ')} — up to {formatBytes(maxBytes)}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="eco-btn-secondary"
                  >
                    Select Leaf Image
                  </button>
                </div>
              ) : (
                <div className="p-4 sm:p-5 space-y-3.5">
                  {/* Scanner viewport */}
                  <div className="relative mx-auto w-full max-w-md overflow-hidden rounded-xl border border-border-strong bg-canvas/85 p-3 flex items-center justify-center min-h-[240px]">
                    <img
                      src={previewUrl}
                      alt="Uploaded leaf preview"
                      className="max-h-[260px] w-auto max-w-full rounded-lg object-contain"
                    />

                    {/* Corner optical reticles */}
                    <span className="pointer-events-none absolute left-2.5 top-2.5 h-5 w-5 border-l-2 border-t-2 border-accent/65 rounded-tl-sm" aria-hidden="true" />
                    <span className="pointer-events-none absolute right-2.5 top-2.5 h-5 w-5 border-r-2 border-t-2 border-accent/65 rounded-tr-sm" aria-hidden="true" />
                    <span className="pointer-events-none absolute bottom-2.5 left-2.5 h-5 w-5 border-b-2 border-l-2 border-accent/65 rounded-bl-sm" aria-hidden="true" />
                    <span className="pointer-events-none absolute bottom-2.5 right-2.5 h-5 w-5 border-b-2 border-r-2 border-accent/65 rounded-br-sm" aria-hidden="true" />

                    {/* Cosmetic scanning overlay — rendered ONLY while real inference is pending */}
                    {predicting && (
                      <div
                        data-testid="plant-scanning-overlay"
                        role="status"
                        aria-live="polite"
                        className="absolute inset-0 bg-canvas/35 backdrop-blur-[1px]"
                      >
                        <div
                          className="eco-scan-line absolute inset-x-3 h-0.5 rounded-full bg-accent"
                          style={{ boxShadow: '0 0 14px 2px var(--color-accent)' }}
                        />
                        <div className="absolute bottom-3 left-1/2 -translate-x-1/2">
                          <span className="inline-flex items-center gap-2 rounded-full border border-accent/40 bg-elevated/95 px-3 py-1 text-[11px] font-medium text-accent shadow-elevated">
                            <span className="h-1.5 w-1.5 rounded-full bg-accent animate-pulse" aria-hidden="true" />
                            Analyzing image...
                          </span>
                        </div>
                      </div>
                    )}
                  </div>

                  {selectedFile && (
                    <div className="flex flex-wrap items-center justify-center gap-2 text-xs text-ink-secondary">
                      <span className="font-medium text-ink break-all">{selectedFile.name}</span>
                      <span className="text-ink-muted">·</span>
                      <span className="tabular-nums text-ink-muted">{formatBytes(selectedFile.size)}</span>
                    </div>
                  )}

                  <div className="flex flex-wrap items-center justify-center gap-2.5">
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="eco-btn-secondary py-2 px-3 text-xs"
                    >
                      <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                      Replace Image
                    </button>
                    <button
                      type="button"
                      onClick={handleClear}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-danger/40 bg-danger-soft px-3 py-2 text-xs font-medium text-danger hover:opacity-90"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      Remove
                    </button>
                  </div>
                </div>
              )}
            </div>

            {uploadError && <ErrorState title="Upload rejected" error={uploadError} />}

            <div className="flex flex-wrap items-center justify-between gap-3">
              <span className="text-xs text-ink-muted">
                Predictions are computed solely from image pixels; filenames are ignored.
              </span>
              <button
                type="button"
                disabled={!selectedFile || predicting || policyInvalid}
                onClick={handlePredict}
                className="eco-btn-primary shrink-0"
              >
                <Play className="h-4 w-4" aria-hidden="true" />
                {predicting ? 'Analyzing Image...' : 'Predict Plant Disease'}
              </button>
            </div>
            </>
            )}
          </div>

          {/* Collapsible compact benchmark reference metadata */}
          <div className="eco-card overflow-hidden">
            <button
              type="button"
              onClick={() => setShowRefs((prev) => !prev)}
              aria-expanded={showRefs}
              className="flex w-full items-center justify-between px-5 py-3.5 text-left hover:bg-elevated/60 transition-colors"
            >
              <div>
                <h2 className="text-sm font-semibold text-ink">
                  Benchmark Reference Samples ({examples.length})
                </h2>
                <p className="text-xs text-ink-muted">
                  Expected outputs for verification samples (raw images not bundled)
                </p>
              </div>
              {showRefs ? (
                <ChevronUp className="h-4 w-4 text-ink-muted shrink-0" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-4 w-4 text-ink-muted shrink-0" aria-hidden="true" />
              )}
            </button>
            {showRefs && (
              <div className="border-t border-borderline p-4">
                {examplesQuery.loading ? (
                  <LoadingState message="Loading benchmark references..." />
                ) : examplesQuery.error ? (
                  <ErrorState error={examplesQuery.error} onRetry={examplesQuery.reload} />
                ) : (
                  <div className="space-y-2.5 overflow-x-auto">
                    {experimentalActive && (
                      <p className="text-[11px] text-ink-muted">
                        Historical unthresholded baseline expectations only — not predictions or
                        treatment advice for your uploaded image.
                      </p>
                    )}
                    <table className="min-w-full divide-y divide-borderline text-xs">
                      <thead className="bg-subtle text-ink-muted">
                        <tr>
                          <th className="px-3 py-2 text-left font-semibold">Sample</th>
                          <th className="px-3 py-2 text-left font-semibold">Dataset Path</th>
                          <th className="px-3 py-2 text-left font-semibold">Model Output</th>
                          <th className="px-3 py-2 text-right font-semibold">Raw Vote Share</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-borderline">
                        {examples.map((ex) => (
                          <tr key={ex.example_id}>
                            <td className="px-3 py-2 font-mono text-ink-secondary whitespace-nowrap">
                              {ex.example_id}
                            </td>
                            <td className="px-3 py-2 font-mono text-[11px] text-ink-muted break-all">
                              {ex.relative_path}
                            </td>
                            <td className="px-3 py-2 text-ink">
                              {ex.reference_predicted_class_name}
                            </td>
                            <td className="px-3 py-2 text-right tabular-nums text-ink-secondary">
                              {ex.reference_confidence !== null
                                ? formatPercent(ex.reference_confidence, 2)
                                : 'Unavailable'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Collapsible supported crops & CP02 scientific validation disclosures */}
          <div className="eco-card overflow-hidden">
            <button
              type="button"
              onClick={() => setShowScope((prev) => !prev)}
              aria-expanded={showScope}
              className="flex w-full items-center justify-between px-5 py-3.5 text-left hover:bg-elevated/60 transition-colors"
            >
              <div>
                <h2 className="text-sm font-semibold text-ink">
                  Supported Plant Scope &amp; Validation Limitations
                </h2>
                <p className="text-xs text-ink-muted">
                  14 supported PlantVillage crops · CP02 selective-prediction audit (t = 0.20)
                </p>
              </div>
              {showScope ? (
                <ChevronUp className="h-4 w-4 text-ink-muted shrink-0" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-4 w-4 text-ink-muted shrink-0" aria-hidden="true" />
              )}
            </button>
            {showScope && (
              <div className="border-t border-borderline p-4 space-y-4 text-xs text-ink-secondary leading-relaxed">
                <div className="space-y-1.5">
                  <div className="font-semibold text-ink">
                    Supported Plant Species ({supportedPlants.length} crops, 38 classes)
                  </div>
                  <p className="text-ink-muted">
                    {supportedPlants.map(formatPlantName).join(' · ')}
                  </p>
                  <p className="text-[11px] text-warning">
                    Closed-set classifier only: unsupported plant species and real-world field
                    photographs are NOT reliably detected (no validated OOD detection).
                  </p>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                  <div className="rounded-lg border border-borderline bg-subtle p-2.5">
                    <div className="text-[10px] uppercase tracking-wide text-ink-muted">Baseline Val Acc</div>
                    <div className="mt-0.5 font-semibold tabular-nums text-ink">80.92%</div>
                    <div className="text-[10px] text-ink-muted">3,430 / 4,239</div>
                  </div>
                  <div className="rounded-lg border border-borderline bg-subtle p-2.5">
                    <div className="text-[10px] uppercase tracking-wide text-ink-muted">Accepted-Subset Acc</div>
                    <div className="mt-0.5 font-semibold tabular-nums text-ink">91.78%</div>
                    <div className="text-[10px] text-ink-muted">2,903 / 3,163 (t = 0.20)</div>
                  </div>
                  <div className="rounded-lg border border-borderline bg-subtle p-2.5">
                    <div className="text-[10px] uppercase tracking-wide text-ink-muted">Coverage / Abstention</div>
                    <div className="mt-0.5 font-semibold tabular-nums text-ink">74.62% / 25.38%</div>
                    <div className="text-[10px] text-ink-muted">1,076 abstained · 260 errors</div>
                  </div>
                </div>

                <p className="text-[11px] text-ink-muted">
                  <strong className="text-ink">Important:</strong> 91.78% applies only to the
                  74.62% accepted subset of the laboratory PlantVillage validation partition and is{' '}
                  <strong className="text-ink">NOT</strong> universal disease classification
                  accuracy.
                </p>

                <ul className="list-disc pl-4 space-y-1 text-[11px] text-ink-muted">
                  <li>
                    <strong className="text-ink">True-class disparity (t = 0.20):</strong> 17/38
                    classes ≥90% accepted accuracy, 21/38 &lt;90%, 12/38 &lt;50% coverage, 14/38
                    small sample (e.g., Apple scab 0/8, Cedar apple rust 0/2, Potato healthy 0/1,
                    Raspberry healthy 2/7, Tomato early blight 5/16, Corn gray leaf spot 6/19,
                    Potato late blight 2/6).
                  </li>
                  <li>
                    <strong className="text-ink">Predicted-class precision (t = 0.20):</strong>{' '}
                    3/38 classes zero accepted; 5/38 &lt;90% precision (Corn NLB 82.81%, Soybean
                    healthy 84.63%, Apple healthy 85.86%, Tomato spider mites 86.32%, Tomato TYLCV
                    88.60%); 12/30 ≥90% precision classes have fewer than 30 accepted predictions.
                  </li>
                  <li>
                    <strong className="text-ink">Provenance &amp; governance:</strong> Uncalibrated
                    Random Forest vote fractions (not probabilities); validation reuse during model
                    selection; previously exposed test partition (11,532 images); laboratory
                    imagery; inferred leaf grouping; experimental policy disabled by default;
                    production activation not authorized.
                  </li>
                </ul>
              </div>
            )}
          </div>
        </div>

        {/* Right: Detection Result */}
        <aside className="space-y-4">
          <div className="eco-card p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-ink">Detection Result</h2>
              {result && presentation && (
                <StatusBadge
                  tone={
                    presentation.kind === 'uncertain' || presentation.kind === 'accepted_experimental'
                      ? 'warning'
                      : 'success'
                  }
                >
                  {presentation.kind === 'uncertain'
                    ? 'Uncertain Result'
                    : presentation.kind === 'accepted_experimental'
                      ? 'Experimental Mode'
                      : 'Completed'}
                </StatusBadge>
              )}
            </div>

            {predictError && <ErrorState title="Image inference failed" error={predictError} />}

            {predicting && (
              <div
                role="status"
                aria-live="polite"
                aria-label="Analyzing leaf image"
                className="space-y-4"
              >
                <div className="rounded-xl border border-borderline bg-subtle p-5 space-y-2.5 flex flex-col items-center">
                  <div className="h-2.5 w-24 rounded eco-skeleton" />
                  <div className="h-6 w-32 rounded eco-skeleton" />
                  <div className="h-2.5 w-16 rounded eco-skeleton mt-1" />
                  <div className="h-4 w-40 rounded eco-skeleton" />
                  <div className="h-5 w-20 rounded-full eco-skeleton mt-1" />
                </div>
                <div className="rounded-xl border border-borderline bg-subtle p-3.5 space-y-2">
                  <div className="flex justify-between gap-2">
                    <div className="h-3 w-28 rounded eco-skeleton" />
                    <div className="h-3 w-12 rounded eco-skeleton" />
                  </div>
                  <div className="h-2.5 w-full rounded-full eco-skeleton" />
                  <div className="h-2.5 w-4/5 rounded eco-skeleton" />
                </div>
                <div className="space-y-2 border-t border-borderline pt-3">
                  <div className="h-3 w-full rounded eco-skeleton" />
                  <div className="h-3 w-5/6 rounded eco-skeleton" />
                  <div className="h-3 w-2/3 rounded eco-skeleton" />
                </div>
              </div>
            )}

            {!predicting && !result && !predictError && (
              <div className="rounded-xl border border-dashed border-border-strong bg-subtle px-4 py-12 text-center text-xs text-ink-muted leading-relaxed">
                <Leaf className="mx-auto mb-2.5 h-6 w-6 text-ink-muted" aria-hidden="true" />
                Upload a leaf image and click{' '}
                <strong className="text-ink">Predict Plant Disease</strong> to run real-time local
                inference.
              </div>
            )}

            <AnimatePresence mode="wait">
              {!predicting && result && presentation && (
                <motion.div
                  key={`${result.prediction.class_id}-${presentation.kind}-${result.elapsed_ms}`}
                  initial={{ opacity: 0, y: 10, scale: 0.98 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
                  className="space-y-4"
                >
                  {presentation.kind === 'uncertain' ? (
                    <>
                      <div
                        data-testid="image-uncertain-panel"
                        className="rounded-xl border border-gold/45 bg-warning-soft p-5 space-y-3 text-center"
                      >
                        <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-full border border-gold/40 bg-surface/70 text-warning">
                          <ShieldAlert className="h-5 w-5" aria-hidden="true" />
                        </div>
                        <div className="space-y-1">
                          <div className="text-[10.5px] font-semibold uppercase tracking-widest text-warning">
                            Result Withheld
                          </div>
                          <div className="text-lg font-semibold text-ink leading-snug">
                            {presentation.headline}
                          </div>
                        </div>
                        <p className="text-xs text-ink-secondary leading-relaxed">
                          {presentation.message}
                        </p>
                        <div className="pt-1 flex justify-center">
                          <StatusBadge tone="warning">No Definitive Diagnosis</StatusBadge>
                        </div>
                      </div>

                      {/* Honest score & threshold visual indicator (zero class label leak) */}
                      <div className="rounded-xl border border-borderline bg-subtle p-3.5 space-y-2">
                        <div className="flex items-center justify-between text-xs gap-2">
                          <span className="font-medium text-ink-secondary">
                            Model Score (raw, uncalibrated)
                          </span>
                          <span
                            data-testid="image-confidence-value"
                            className="font-semibold tabular-nums text-ink"
                          >
                            {confidenceDisplayText}
                          </span>
                        </div>
                        {presentation.scoreStatus === 'valid' && presentation.sanitizedConfidence !== null ? (
                          <div className="relative h-2.5 w-full rounded-full bg-elevated overflow-hidden">
                            <motion.div
                              initial={{ width: 0 }}
                              animate={{
                                width: `${Math.min(100, Math.max(0, presentation.sanitizedConfidence * 100))}%`,
                              }}
                              transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
                              className="h-full rounded-full bg-warning"
                            />
                            <span
                              title={`Experimental threshold ${(presentation.threshold ?? QUALIFIED_GLOBAL_THRESHOLD).toFixed(2)}`}
                              className="absolute inset-y-0 w-0.5 bg-ink/80"
                              style={{ left: `${(presentation.threshold ?? QUALIFIED_GLOBAL_THRESHOLD) * 100}%` }}
                              aria-hidden="true"
                            />
                          </div>
                        ) : (
                          <p className="text-[11px] text-warning leading-relaxed">
                            Estimator provides no calibrated probability scores.
                          </p>
                        )}
                        <p className="text-[11px] text-ink-muted leading-relaxed">
                          Experimental global threshold:{' '}
                          <span className="font-mono text-ink">
                            {(presentation.threshold ?? QUALIFIED_GLOBAL_THRESHOLD).toFixed(2)}
                          </span>{' '}
                          (20.00%). Verify the leaf is from a supported crop under clear lighting or
                          consult a qualified agricultural specialist.
                        </p>
                      </div>

                      <div className="rounded-xl border border-borderline bg-subtle p-3 space-y-1.5 text-[11px] text-ink-muted leading-relaxed">
                        <div className="font-semibold text-ink">
                          Supported Plants ({presentation.supportedPlants.length})
                        </div>
                        <p>{presentation.supportedPlants.map(formatPlantName).join(' · ')}</p>
                        <p className="text-warning">
                          Does not detect unsupported species or validated out-of-distribution
                          images.
                        </p>
                      </div>

                      <dl className="space-y-1.5 text-xs border-t border-borderline pt-3">
                        <div className="flex justify-between gap-2">
                          <dt className="text-ink-muted">Decision</dt>
                          <dd className="font-mono text-[11px] text-ink text-right">
                            {presentation.decision}
                          </dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-ink-muted">Model</dt>
                          <dd className="text-ink text-right">{result.model_name}</dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-ink-muted">Dimensions</dt>
                          <dd className="font-mono text-ink tabular-nums">
                            {result.image_info.width}×{result.image_info.height} ({result.image_info.format})
                          </dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-ink-muted">File Size</dt>
                          <dd className="font-mono text-ink tabular-nums">
                            {formatBytes(result.image_info.size_bytes)}
                          </dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-ink-muted inline-flex items-center gap-1">
                            <Clock className="h-3 w-3" aria-hidden="true" /> Duration
                          </dt>
                          <dd className="font-mono text-ink tabular-nums">
                            {formatDurationMs(result.elapsed_ms)}
                          </dd>
                        </div>
                      </dl>
                    </>
                  ) : (
                    <>
                      {presentation.kind === 'accepted_experimental' && (
                        <div
                          data-testid="image-experimental-banner"
                          className="rounded-xl border border-gold/40 bg-warning-soft px-3.5 py-2.5 text-[11px] text-ink-secondary leading-relaxed flex items-start gap-2"
                        >
                          <AlertTriangle className="h-4 w-4 text-warning shrink-0 mt-0.5" aria-hidden="true" />
                          <span>
                            <strong className="text-ink">Experimental mode (t = 0.20):</strong>{' '}
                            Score meets the candidate threshold, but accepted predictions are{' '}
                            <strong className="text-ink">NOT guaranteed correct</strong> (260 of
                            3,163 accepted validation images were misclassified; uncalibrated score,
                            not a disease probability). Unsupported species are not detected.
                          </span>
                        </div>
                      )}

                      <div className="rounded-xl border border-primary/35 bg-primary-soft p-5 space-y-2.5 text-center">
                        <div>
                          <div className="text-[10.5px] font-semibold uppercase tracking-widest text-accent">
                            Predicted Plant
                          </div>
                          <div className="mt-0.5 text-xl font-semibold text-ink">
                            {result.prediction.plant ?? result.prediction.label}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10.5px] font-semibold uppercase tracking-widest text-ink-muted">
                            Condition
                          </div>
                          <div className="mt-0.5 text-sm font-medium text-ink">
                            {result.prediction.disease ?? result.prediction.label}
                          </div>
                        </div>
                        <div className="pt-1 flex justify-center">
                          {result.prediction.is_healthy === true ? (
                            <StatusBadge tone="success">Healthy</StatusBadge>
                          ) : result.prediction.is_healthy === false ? (
                            <StatusBadge tone="danger">Diseased</StatusBadge>
                          ) : (
                            <StatusBadge tone="neutral">Status unavailable</StatusBadge>
                          )}
                        </div>
                      </div>

                      {/* Honest confidence indicator — rendered ONLY after prediction returns */}
                      <div className="rounded-xl border border-borderline bg-subtle p-3.5 space-y-2">
                        <div className="flex items-center justify-between text-xs gap-2">
                          <span className="font-medium text-ink-secondary">
                            Model Confidence (raw)
                          </span>
                          <span
                            data-testid="image-confidence-value"
                            className="font-semibold tabular-nums text-ink"
                          >
                            {confidenceDisplayText}
                          </span>
                        </div>
                        {presentation.scoreStatus === 'valid' && presentation.sanitizedConfidence !== null ? (
                          <div className="relative h-2.5 w-full rounded-full bg-elevated overflow-hidden">
                            <motion.div
                              initial={{ width: 0 }}
                              animate={{
                                width: `${Math.min(100, Math.max(0, presentation.sanitizedConfidence * 100))}%`,
                              }}
                              transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
                              className="h-full rounded-full bg-primary"
                            />
                            {presentation.threshold !== null && (
                              <span
                                title={`Experimental threshold ${presentation.threshold.toFixed(2)}`}
                                className="absolute inset-y-0 w-0.5 bg-ink/80"
                                style={{ left: `${presentation.threshold * 100}%` }}
                                aria-hidden="true"
                              />
                            )}
                          </div>
                        ) : (
                          <p className="text-[11px] text-warning leading-relaxed">
                            Estimator provides no calibrated probability scores.
                          </p>
                        )}
                        <p className="text-[11px] text-ink-muted leading-relaxed">
                          Raw uncalibrated score across 38 lab-trained PlantVillage classes (14
                          supported crops). Not a calibrated disease probability.
                        </p>
                      </div>

                      <dl className="space-y-1.5 text-xs border-t border-borderline pt-3">
                        <div className="flex justify-between gap-2">
                          <dt className="text-ink-muted">Class Label</dt>
                          <dd className="font-mono text-[11px] text-ink text-right break-all">
                            {result.prediction.class_name ?? result.prediction.label}
                          </dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-ink-muted">Model</dt>
                          <dd className="text-ink text-right">{result.model_name}</dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-ink-muted">Dimensions</dt>
                          <dd className="font-mono text-ink tabular-nums">
                            {result.image_info.width}×{result.image_info.height} ({result.image_info.format})
                          </dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-ink-muted">File Size</dt>
                          <dd className="font-mono text-ink tabular-nums">
                            {formatBytes(result.image_info.size_bytes)}
                          </dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-ink-muted inline-flex items-center gap-1">
                            <Clock className="h-3 w-3" aria-hidden="true" /> Duration
                          </dt>
                          <dd className="font-mono text-ink tabular-nums">
                            {formatDurationMs(result.elapsed_ms)}
                          </dd>
                        </div>
                      </dl>
                    </>
                  )}

                  {exportPayload && (
                    <ExportResultBar
                      filenameBase={exportFilenameBase}
                      data={
                        localResultMeta
                          ? presentation.abstained
                            ? {
                                ...exportPayload,
                                data_source: localResultMeta.source.dataset_name,
                                record_id: localResultMeta.source.record_id,
                                split: localResultMeta.source.split,
                                evaluation_status: localResultMeta.evaluation.status,
                                evaluation_correct: null,
                              }
                            : {
                                ...exportPayload,
                                data_source: localResultMeta.source.dataset_name,
                                record_id: localResultMeta.source.record_id,
                                split: localResultMeta.source.split,
                                dataset_ground_truth_class: localResultMeta.ground_truth.class_name,
                                evaluation_status: localResultMeta.evaluation.status,
                                evaluation_correct: localResultMeta.evaluation.correct,
                              }
                          : exportPayload
                      }
                    />
                  )}

                  <DatasetComparisonCard
                    task="images"
                    sourceLabel={
                      localResultMeta ? localResultMeta.source.dataset_name : 'Custom Upload'
                    }
                    recordId={
                      localResultMeta
                        ? localResultMeta.source.record_id
                        : selectedFile?.name ?? 'uploaded-image'
                    }
                    split={localResultMeta ? localResultMeta.source.split : 'unknown'}
                    splitNote={
                      localResultMeta
                        ? localResultMeta.source.split_note
                        : 'Custom uploaded image has no verified dataset split membership.'
                    }
                    actualLabel={
                      localResultMeta ? localResultMeta.ground_truth.label : null
                    }
                    predictionLabel={
                      presentation.abstained
                        ? 'Uncertain (Abstained — no definitive diagnosis)'
                        : `${result.prediction.plant ?? result.prediction.label} · ${result.prediction.disease ?? result.prediction.class_name ?? ''}`
                    }
                    confidence={presentation.sanitizedConfidence}
                    confidenceLabel="Raw Vote Share (uncalibrated)"
                    abstained={presentation.abstained}
                    isCorrect={localResultMeta ? localResultMeta.evaluation.correct : null}
                    elapsedMs={result.elapsed_ms}
                    hasGroundTruth={Boolean(localResultMeta)}
                    isCustomInput={!localResultMeta}
                  />
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </aside>
      </div>
    </PageTransition>
  );
}
