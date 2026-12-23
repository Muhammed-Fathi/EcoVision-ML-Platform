import type { NeuralPredictResponse, NeuralScoreType } from '../types/neuralKnowledge';
import { formatBytes } from './formatters';

const ALLOWED_MIME = [
  'image/jpeg',
  'image/jpg',
  'image/png',
  'image/webp',
  'image/bmp',
  'image/x-ms-bmp',
  'image/tiff',
];
const ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'];
const CASE_THUMBNAIL_PATH = /^\/api\/v1\/neural-knowledge\/cases\/[0-9a-f]{64}$/;

/** Client-side pre-check mirroring the classical uploader; the server re-validates. */
export function validateLeafFile(file: File, maxBytes: number): string | null {
  if (file.size === 0) return 'The selected file is empty (0 bytes). Choose a valid leaf image.';
  if (file.size > maxBytes) {
    return `File exceeds the upload limit of ${formatBytes(maxBytes)} (selected: ${formatBytes(file.size)}).`;
  }
  if (file.type) {
    return ALLOWED_MIME.includes(file.type.toLowerCase())
      ? null
      : `Unsupported file type "${file.type}". Use JPEG, PNG, WEBP, BMP or TIFF.`;
  }
  const dot = file.name.lastIndexOf('.');
  const extension = dot >= 0 ? file.name.slice(dot).toLowerCase() : '';
  return ALLOWED_EXTENSIONS.includes(extension)
    ? null
    : `Unsupported file extension "${extension || '(none)'}". Use JPEG, PNG, WEBP, BMP or TIFF.`;
}

export function safeThumbnailUrl(url: unknown): string | null {
  return typeof url === 'string' && CASE_THUMBNAIL_PATH.test(url) ? url : null;
}

export function safeSourceUrl(url: unknown): string | null {
  if (typeof url !== 'string') return null;
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:' ? parsed.href : null;
  } catch {
    return null;
  }
}

export function describeClass(className: string): { plant: string; condition: string } {
  const [plant, condition = ''] = className.split('___');
  const clean = (value: string) => value.replace(/_/g, ' ').replace(/\s+/g, ' ').trim();
  return { plant: clean(plant), condition: clean(condition) };
}

export function scoreTypeLabel(scoreType: NeuralScoreType): string {
  return scoreType === 'temperature_scaled_softmax'
    ? 'Temperature-scaled softmax score'
    : 'Softmax score (uncalibrated)';
}

/** Only a supported decision with a prediction may show diagnostic content. */
export function isSupported(
  result: NeuralPredictResponse,
): result is NeuralPredictResponse & { prediction: NonNullable<NeuralPredictResponse['prediction']> } {
  return result.decision === 'supported' && result.prediction !== null;
}

/** Export/history payload. Withheld results never carry diagnostic fields. */
export function buildNeuralExportPayload(
  result: NeuralPredictResponse,
  requestMs: number,
): Record<string, unknown> {
  const base = {
    analysis: 'neural_knowledge_experimental',
    schema_version: result.schema_version,
    model_sha256: result.model_sha256,
    decision: result.decision,
    reasons: result.reasoning.reasons,
    applied_rules: result.reasoning.applied_rules,
    limitations: result.limitations,
    client_request_ms: Math.round(requestMs),
  };
  if (!isSupported(result)) return base;
  return {
    ...base,
    class_id: result.prediction.class_id,
    class_name: result.prediction.class_name,
    score: result.prediction.score,
    score_type: result.prediction.score_type,
    similar_cases: result.similar_cases.map((item) => ({
      case_id: item.case_id,
      class_name: item.class_name,
      cosine_similarity: item.cosine_similarity,
    })),
    knowledge_sources: (result.knowledge?.sources ?? [])
      .map((source) => safeSourceUrl(source.url))
      .filter((url): url is string => url !== null),
    explanation_status: result.explanation.status,
  };
}
