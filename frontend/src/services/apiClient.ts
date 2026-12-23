import type {
  ApiErrorEnvelope,
  ClassificationExampleItem,
  ClassificationPredictRequest,
  ClassificationPredictResponse,
  ClassificationSchemaResponse,
  DatasetDetailResponse,
  DatasetExamplesResponse,
  DatasetQualityResponse,
  DatasetsListResponse,
  DatasetSplitsResponse,
  HealthLiveResponse,
  HealthReadyResponse,
  ImageExampleItem,
  ImagePredictResponse,
  ImagesSchemaResponse,
  LocalAirQualitySequenceResponse,
  LocalAirQualityStatus,
  LocalForestDatasetStatus,
  LocalForestRecordResponse,
  LocalImageDatasetStatus,
  LocalImagePredictResponse,
  LocalImageRecordDetail,
  LocalImageRecordsPage,
  ModelComparisonResponse,
  ModelDetailResponse,
  ModelMetricsResponse,
  ModelsListResponse,
  ProjectId,
  RegressionExampleItem,
  RegressionPredictRequest,
  RegressionPredictResponse,
  RegressionSchemaResponse,
} from '../types/api';
import type { NeuralPredictResponse, NeuralStatusResponse } from '../types/neuralKnowledge';

const API_BASE = '/api/v1';

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: unknown;

  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

function isErrorEnvelope(value: unknown): value is ApiErrorEnvelope {
  if (!value || typeof value !== 'object') return false;
  const err = (value as { error?: unknown }).error;
  return (
    Boolean(err) &&
    typeof err === 'object' &&
    typeof (err as { code?: unknown }).code === 'string' &&
    typeof (err as { message?: unknown }).message === 'string'
  );
}

function friendlyStatusFallback(status: number): string {
  switch (status) {
    case 400:
      return 'The request was malformed or contained invalid headers.';
    case 404:
      return 'The requested resource was not found on the backend.';
    case 413:
      return 'The uploaded file or request body exceeds the API size limit.';
    case 415:
      return 'Unsupported media type. Upload a JPEG, PNG, WEBP, BMP, or TIFF image.';
    case 422:
      return 'Input validation failed. Please review the highlighted fields.';
    case 502:
    case 504:
      return 'Backend API server is unreachable through the proxy. Confirm FastAPI is running on port 8000.';
    case 503:
      return 'Model artifact unavailable or inference service is currently busy.';
    default:
      return `Request failed with HTTP ${status}.`;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: {
        Accept: 'application/json',
        ...(init?.headers ?? {}),
      },
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiClientError(
      0,
      'NETWORK_ERROR',
      'Unable to reach the EcoVision backend API. Verify the FastAPI server is running.',
    );
  }

  let body: unknown = null;
  const text = await response.text();
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = null;
    }
  }

  if (!response.ok) {
    if (isErrorEnvelope(body)) {
      throw new ApiClientError(
        response.status,
        body.error.code,
        body.error.message,
        body.error.details,
      );
    }
    throw new ApiClientError(
      response.status,
      `HTTP_${response.status}`,
      friendlyStatusFallback(response.status),
    );
  }

  if (body === null) {
    throw new ApiClientError(
      response.status,
      'INVALID_JSON_RESPONSE',
      'The backend returned an empty or non-JSON response.',
    );
  }

  return body as T;
}

function getModelSchema(project: 'regression', signal?: AbortSignal): Promise<RegressionSchemaResponse>;
function getModelSchema(project: 'classification', signal?: AbortSignal): Promise<ClassificationSchemaResponse>;
function getModelSchema(project: 'images', signal?: AbortSignal): Promise<ImagesSchemaResponse>;
function getModelSchema(project: ProjectId, signal?: AbortSignal) {
  return requestJson<RegressionSchemaResponse | ClassificationSchemaResponse | ImagesSchemaResponse>(
    `/models/${project}/schema`,
    { signal },
  );
}

export const apiClient = {
  getHealthLive(signal?: AbortSignal) {
    return requestJson<HealthLiveResponse>('/health/live', { signal });
  },

  async getHealthReady(signal?: AbortSignal): Promise<{ ok: boolean; status: number; data: HealthReadyResponse }> {
    let response: Response;
    try {
      response = await fetch(`${API_BASE}/health/ready`, {
        signal,
        headers: { Accept: 'application/json' },
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        throw err;
      }
      throw new ApiClientError(
        0,
        'NETWORK_ERROR',
        'Unable to reach the EcoVision backend readiness endpoint.',
      );
    }
    const text = await response.text();
    let body: unknown = null;
    try {
      body = text ? JSON.parse(text) : null;
    } catch {
      body = null;
    }
    if (body && typeof body === 'object' && 'projects' in body && 'ready' in body) {
      return { ok: response.ok, status: response.status, data: body as HealthReadyResponse };
    }
    if (isErrorEnvelope(body)) {
      throw new ApiClientError(response.status, body.error.code, body.error.message, body.error.details);
    }
    throw new ApiClientError(response.status, `HTTP_${response.status}`, friendlyStatusFallback(response.status));
  },

  getModels(signal?: AbortSignal) {
    return requestJson<ModelsListResponse>('/models', { signal });
  },

  getModelDetail(project: ProjectId, signal?: AbortSignal) {
    return requestJson<ModelDetailResponse>(`/models/${project}`, { signal });
  },

  getModelSchema,

  getModelMetrics(project: ProjectId, signal?: AbortSignal) {
    return requestJson<ModelMetricsResponse>(`/models/${project}/metrics`, { signal });
  },

  getModelComparison(project: ProjectId, signal?: AbortSignal) {
    return requestJson<ModelComparisonResponse>(`/models/${project}/comparison`, { signal });
  },

  getDatasets(signal?: AbortSignal) {
    return requestJson<DatasetsListResponse>('/datasets', { signal });
  },

  getDatasetDetail(project: ProjectId, signal?: AbortSignal) {
    return requestJson<DatasetDetailResponse>(`/datasets/${project}`, { signal });
  },

  getDatasetQuality(project: ProjectId, signal?: AbortSignal) {
    return requestJson<DatasetQualityResponse>(`/datasets/${project}/quality`, { signal });
  },

  getDatasetSplits(project: ProjectId, signal?: AbortSignal) {
    return requestJson<DatasetSplitsResponse>(`/datasets/${project}/splits`, { signal });
  },

  getRegressionExamples(signal?: AbortSignal) {
    return requestJson<DatasetExamplesResponse<RegressionExampleItem>>('/datasets/regression/examples', {
      signal,
    });
  },

  getClassificationExamples(signal?: AbortSignal) {
    return requestJson<DatasetExamplesResponse<ClassificationExampleItem>>(
      '/datasets/classification/examples',
      { signal },
    );
  },

  getImageExamples(signal?: AbortSignal) {
    return requestJson<DatasetExamplesResponse<ImageExampleItem>>('/datasets/images/examples', {
      signal,
    });
  },

  predictRegression(payload: RegressionPredictRequest, signal?: AbortSignal) {
    return requestJson<RegressionPredictResponse>('/predict/regression', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
  },

  predictClassification(payload: ClassificationPredictRequest, signal?: AbortSignal) {
    return requestJson<ClassificationPredictResponse>('/predict/classification', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
  },

  predictImages(file: File, signal?: AbortSignal) {
    const formData = new FormData();
    formData.append('file', file);
    return requestJson<ImagePredictResponse>('/predict/images', {
      method: 'POST',
      body: formData,
      signal,
    });
  },

  // --- Opt-in experimental neural-knowledge analysis (A6) ---
  getNeuralKnowledgeStatus(signal?: AbortSignal) {
    return requestJson<NeuralStatusResponse>('/neural-knowledge/status', { signal });
  },

  analyzeWithNeuralKnowledge(file: File, signal?: AbortSignal) {
    const formData = new FormData();
    formData.append('image', file);
    return requestJson<NeuralPredictResponse>('/neural-knowledge/predict', {
      method: 'POST',
      body: formData,
      signal,
    });
  },

  // --- Opt-in, localhost-restricted Local Dataset Browsing (CP04) ---
  getLocalImageStatus(signal?: AbortSignal) {
    return requestJson<LocalImageDatasetStatus>('/local-datasets/images/status', { signal });
  },

  getLocalImageRecords(
    params: { plant?: string; class_name?: string; split?: string; offset?: number; limit?: number },
    signal?: AbortSignal,
  ) {
    const qs = new URLSearchParams();
    if (params.plant) qs.set('plant', params.plant);
    if (params.class_name) qs.set('class_name', params.class_name);
    if (params.split) qs.set('split', params.split);
    if (params.offset !== undefined) qs.set('offset', String(params.offset));
    if (params.limit !== undefined) qs.set('limit', String(params.limit));
    return requestJson<LocalImageRecordsPage>(`/local-datasets/images/records?${qs.toString()}`, { signal });
  },

  getLocalImageRandom(
    params: { plant?: string; class_name?: string; split?: string },
    signal?: AbortSignal,
  ) {
    const qs = new URLSearchParams();
    if (params.plant) qs.set('plant', params.plant);
    if (params.class_name) qs.set('class_name', params.class_name);
    if (params.split) qs.set('split', params.split);
    return requestJson<LocalImageRecordDetail>(`/local-datasets/images/records/random?${qs.toString()}`, { signal });
  },

  getLocalImageDetail(
    recordId: string,
    params: { plant?: string; class_name?: string; split?: string },
    signal?: AbortSignal,
  ) {
    const qs = new URLSearchParams();
    if (params.plant) qs.set('plant', params.plant);
    if (params.class_name) qs.set('class_name', params.class_name);
    if (params.split) qs.set('split', params.split);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return requestJson<LocalImageRecordDetail>(`/local-datasets/images/records/${recordId}${suffix}`, { signal });
  },

  predictLocalImage(recordId: string, signal?: AbortSignal) {
    return requestJson<LocalImagePredictResponse>(`/local-datasets/images/records/${recordId}/predict`, {
      method: 'POST',
      signal,
    });
  },

  getLocalAirQualityStatus(signal?: AbortSignal) {
    return requestJson<LocalAirQualityStatus>('/local-datasets/regression/status', { signal });
  },

  getLocalAirQualitySequence(station: string, timestamp: string, signal?: AbortSignal) {
    const qs = new URLSearchParams({ station, timestamp });
    return requestJson<LocalAirQualitySequenceResponse>(`/local-datasets/regression/sequence?${qs.toString()}`, {
      signal,
    });
  },

  getLocalAirQualityRandom(
    params: { station?: string; split?: string; require_observed_target?: boolean },
    signal?: AbortSignal,
  ) {
    const qs = new URLSearchParams();
    if (params.station) qs.set('station', params.station);
    if (params.split) qs.set('split', params.split);
    if (params.require_observed_target !== undefined) {
      qs.set('require_observed_target', String(params.require_observed_target));
    }
    return requestJson<LocalAirQualitySequenceResponse>(
      `/local-datasets/regression/sequence/random?${qs.toString()}`,
      { signal },
    );
  },

  getLocalForestStatus(signal?: AbortSignal) {
    return requestJson<LocalForestDatasetStatus>('/local-datasets/classification/status', { signal });
  },

  getLocalForestRecord(recordId: number, coverType?: number, signal?: AbortSignal) {
    const suffix = coverType !== undefined ? `?cover_type=${coverType}` : '';
    return requestJson<LocalForestRecordResponse>(`/local-datasets/classification/records/${recordId}${suffix}`, {
      signal,
    });
  },

  getLocalForestRandom(coverType?: number, signal?: AbortSignal) {
    const suffix = coverType !== undefined ? `?cover_type=${coverType}` : '';
    return requestJson<LocalForestRecordResponse>(`/local-datasets/classification/records/random${suffix}`, {
      signal,
    });
  },

  getTemplateDownloadUrl(project: 'regression' | 'classification', format: 'csv' | 'json') {
    return `${API_BASE}/local-datasets/${project}/templates/${format}`;
  },
};
