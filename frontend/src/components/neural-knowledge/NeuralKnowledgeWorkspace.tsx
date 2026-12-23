import { Loader2, Play, RefreshCw, Trash2, UploadCloud } from 'lucide-react';
import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { useAsyncData } from '../../hooks/useAsyncData';
import { apiClient } from '../../services/apiClient';
import type { NeuralPredictResponse } from '../../types/neuralKnowledge';
import { formatBytes } from '../../utils/formatters';
import {
  buildNeuralExportPayload,
  describeClass,
  isSupported,
  validateLeafFile,
} from '../../utils/neuralKnowledge';
import { recordPrediction } from '../../utils/predictionHistory';
import { ExportResultBar } from '../ExportResultBar';
import { ErrorState } from '../StatePanels';
import { StatusBadge } from '../StatusBadge';
import { NeuralResultView } from './NeuralResultView';
import { NeuralStatusCard } from './NeuralStatusCard';

interface Analysis {
  response: NeuralPredictResponse;
  requestMs: number;
}

const DECISION_BADGE = {
  supported: { tone: 'info', label: 'Supported · Experimental' },
  uncertain: { tone: 'warning', label: 'Uncertain' },
  unavailable: { tone: 'neutral', label: 'Unavailable' },
} as const;

function recordHistory({ response, requestMs }: Analysis) {
  let detail = 'No diagnosis issued';
  if (isSupported(response)) {
    const derived = describeClass(response.prediction.class_name);
    detail = `${response.knowledge?.plant ?? derived.plant} · ${response.knowledge?.condition ?? derived.condition}`;
  }
  // History stores no image bytes and no diagnosis for withheld results.
  recordPrediction({
    project: 'images',
    route: '/plant-disease',
    title: 'Neural Knowledge (Experimental)',
    headline: isSupported(response) ? 'Supported (experimental)' : 'Withheld (no diagnosis)',
    detail,
    modelName: 'Neural knowledge (experimental)',
    elapsedMs: requestMs,
    exportData: buildNeuralExportPayload(response, requestMs),
  });
}

export function NeuralKnowledgeWorkspace() {
  const statusQuery = useAsyncData((signal) => apiClient.getNeuralKnowledgeStatus(signal), []);
  const status = statusQuery.data;
  const maxBytes = status?.max_upload_bytes ?? 10 * 1024 * 1024;

  const inputRef = useRef<HTMLInputElement>(null);
  const requestSeqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);
  useEffect(
    () => () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    },
    [previewUrl],
  );

  /** Abort any in-flight request and drop results tied to the previous image. */
  const reset = () => {
    requestSeqRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    setPending(false);
    setError(null);
    setUploadError(null);
    setAnalysis(null);
  };

  const accept = (next: File | null) => {
    reset();
    if (!next) return;
    const problem = validateLeafFile(next, maxBytes);
    if (problem) {
      setFile(null);
      setPreviewUrl(null);
      setUploadError(problem);
      return;
    }
    setFile(next);
    setPreviewUrl(URL.createObjectURL(next));
  };

  const clear = () => {
    reset();
    setFile(null);
    setPreviewUrl(null);
  };

  const analyze = async () => {
    if (!file) return;
    reset();
    const requestId = requestSeqRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setPending(true);
    const started = performance.now();
    try {
      const response = await apiClient.analyzeWithNeuralKnowledge(file, controller.signal);
      if (requestId !== requestSeqRef.current) return;
      const next = { response, requestMs: performance.now() - started };
      setAnalysis(next);
      recordHistory(next);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      if (requestId !== requestSeqRef.current) return;
      setError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      if (requestId === requestSeqRef.current) {
        abortRef.current = null;
        setPending(false);
      }
    }
  };

  const handleInput = (event: ChangeEvent<HTMLInputElement>) => {
    accept(event.target.files?.[0] ?? null);
    event.target.value = '';
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
    accept(event.dataTransfer.files?.[0] ?? null);
  };

  const decision = analysis ? DECISION_BADGE[analysis.response.decision] : null;

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-3 xl:items-start">
      <div className="xl:col-span-2 space-y-5">
        {statusQuery.loading && !status ? (
          <div role="status" className="eco-card flex items-center gap-3 px-5 py-4 text-sm text-ink-secondary">
            <Loader2 className="h-4 w-4 animate-spin text-accent" aria-hidden="true" />
            Checking the neural knowledge service...
          </div>
        ) : statusQuery.error ? (
          <ErrorState
            title="Neural knowledge status unavailable"
            error={statusQuery.error}
            onRetry={statusQuery.reload}
          />
        ) : (
          status && <NeuralStatusCard status={status} />
        )}

        {status?.can_predict && (
          <div className="eco-card p-5 space-y-4">
            <div
              onDragOver={(event) => {
                event.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              className={`rounded-2xl border-2 border-dashed transition-colors ${
                dragActive ? 'border-accent bg-primary-soft' : 'border-border-strong bg-subtle'
              }`}
            >
              <input
                ref={inputRef}
                id="neural-image-input"
                type="file"
                accept=".jpg,.jpeg,.png,.webp,.bmp,.tif,.tiff,image/jpeg,image/png,image/webp,image/bmp,image/tiff"
                onChange={handleInput}
                aria-label="Leaf image for experimental analysis"
                className="sr-only"
              />
              {previewUrl && file ? (
                <div className="p-4 space-y-3">
                  <img
                    src={previewUrl}
                    alt="Selected leaf preview"
                    className="mx-auto max-h-[260px] w-auto max-w-full rounded-lg object-contain"
                  />
                  <p className="text-center text-xs text-ink-secondary break-all">
                    {file.name} · {formatBytes(file.size)}
                  </p>
                  <div className="flex flex-wrap justify-center gap-2.5">
                    <button type="button" onClick={() => inputRef.current?.click()} className="eco-btn-secondary py-2 px-3 text-xs">
                      <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                      Replace Image
                    </button>
                    <button type="button" onClick={clear} className="eco-btn-ghost py-2 px-3 text-xs text-danger">
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      Clear
                    </button>
                  </div>
                </div>
              ) : (
                <div className="px-6 py-10 text-center space-y-3">
                  <UploadCloud className="mx-auto h-6 w-6 text-accent" aria-hidden="true" />
                  <p className="text-sm font-semibold text-ink">Drop a leaf photograph for experimental analysis</p>
                  <p className="text-xs text-ink-muted">JPEG · PNG · WEBP · BMP · TIFF, up to {formatBytes(maxBytes)}</p>
                  <button type="button" onClick={() => inputRef.current?.click()} className="eco-btn-secondary">
                    Select Leaf Image
                  </button>
                </div>
              )}
            </div>
            {uploadError && <ErrorState title="Upload rejected" error={uploadError} />}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <span className="text-xs text-ink-muted">
                The image is analysed by this server only and is not stored in history.
              </span>
              <button type="button" disabled={!file || pending} onClick={() => void analyze()} className="eco-btn-primary">
                <Play className="h-4 w-4" aria-hidden="true" />
                {pending ? 'Analyzing...' : 'Run Experimental Analysis'}
              </button>
            </div>
          </div>
        )}
      </div>

      <aside className="space-y-4">
        <div className="eco-card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-ink">Neural Analysis</h2>
            {decision && (
              <span data-testid="neural-decision">
                <StatusBadge tone={decision.tone}>{decision.label}</StatusBadge>
              </span>
            )}
          </div>
          <div aria-live="polite" className="space-y-4">
            {error && <ErrorState title="Experimental analysis failed" error={error} />}
            {pending && (
              <div role="status" className="flex items-center gap-2 text-xs text-ink-secondary">
                <Loader2 className="h-4 w-4 animate-spin text-accent" aria-hidden="true" />
                Analyzing leaf image...
              </div>
            )}
            {!pending && !error && !analysis && (
              <p className="rounded-xl border border-dashed border-border-strong bg-subtle px-4 py-10 text-center text-xs text-ink-muted">
                {status && !status.can_predict
                  ? 'Experimental analysis is not available on this server.'
                  : 'Select a leaf image and run the experimental analysis.'}
              </p>
            )}
            {analysis && (
              <>
                <NeuralResultView result={analysis.response} />
                <ExportResultBar
                  filenameBase="ecovision-neural-analysis"
                  data={buildNeuralExportPayload(analysis.response, analysis.requestMs)}
                />
              </>
            )}
          </div>
        </div>
      </aside>
    </div>
  );
}
