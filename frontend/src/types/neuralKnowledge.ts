/** REST types for the experimental neural-knowledge analysis (CP00 v1 contract). */

export type NeuralDecision = 'supported' | 'uncertain' | 'unavailable';
export type NeuralScoreType = 'softmax_uncalibrated' | 'temperature_scaled_softmax';
export type NeuralServiceState = 'disabled' | 'missing' | 'invalid' | 'limited' | 'ready';

export interface NeuralComponentStatus {
  status: 'ok' | 'missing' | 'invalid' | 'not_checked';
  detail: string;
}

export interface NeuralStatusResponse {
  schema_version: '1.0';
  experimental: true;
  enabled: boolean;
  state: NeuralServiceState;
  can_predict: boolean;
  model_sha256: string | null;
  score_type: NeuralScoreType | null;
  max_upload_bytes: number;
  thumbnails_available: boolean;
  components: {
    model: NeuralComponentStatus;
    case_index: NeuralComponentStatus;
    policy: NeuralComponentStatus;
    facts: NeuralComponentStatus;
    attribution: NeuralComponentStatus;
  };
  limitations: string[];
}

export interface NeuralPrediction {
  class_id: number;
  class_name: string;
  score: number;
  score_type: NeuralScoreType;
}

export interface NeuralSimilarCase {
  case_id: string;
  class_id: number;
  class_name: string;
  cosine_similarity: number;
  thumbnail_url: string | null;
}

export interface NeuralKnowledgeSource {
  title?: string;
  url?: string;
  publisher?: string;
  accessed_date?: string;
  accessed?: string;
  supported_fields?: string[];
}

export interface NeuralKnowledge {
  class_id: number;
  class_name: string;
  plant?: string;
  condition?: string;
  description?: string;
  short_description?: string;
  is_healthy?: boolean;
  healthy?: boolean;
  healthy_indicator?: boolean;
  typical_visual_signs?: string[];
  limitations?: string[];
  sources?: NeuralKnowledgeSource[];
}

export interface NeuralPredictResponse {
  schema_version: '1.0';
  model_sha256: string;
  decision: NeuralDecision;
  prediction: NeuralPrediction | null;
  similar_cases: NeuralSimilarCase[];
  knowledge: NeuralKnowledge | null;
  explanation: {
    method: 'Grad-CAM';
    status: 'ok' | 'unavailable';
    overlay_png_base64: string | null;
    reason: string | null;
  };
  reasoning: { reasons: string[]; applied_rules: string[] };
  limitations: string[];
}
