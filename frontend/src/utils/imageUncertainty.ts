/**
 * Pure frontend uncertainty presentation resolver and consistency guard (A5.1 CP03).
 *
 * Scientific invariants:
 * - Default mode is strictly disabled (existing no-threshold behavior preserved).
 * - In experimental mode, enforces the qualified global threshold (0.20) client-side
 *   as a consistency guard against backend/frontend mismatches or malformed scores.
 * - Missing, malformed, NaN, infinite, boolean, string, or out-of-range scores
 *   ALWAYS fail closed to an uncertain/abstained presentation when experimental mode
 *   is active, and are never displayed as valid percentages in either mode.
 * - Never emits disease diagnosis, Healthy/Diseased badges, class labels, or
 *   treatment advice when abstained.
 * - Never describes raw model scores as calibrated disease probabilities or claims
 *   validated out-of-distribution (OOD) / unsupported-species detection.
 */
import type { ImagePredictResponse, ImageUncertaintyPolicySchema } from '../types/api';

export const QUALIFIED_GLOBAL_THRESHOLD = 0.2;

export const DEFAULT_SUPPORTED_PLANTS: readonly string[] = [
  'Apple',
  'Blueberry',
  'Cherry_(including_sour)',
  'Corn_(maize)',
  'Grape',
  'Orange',
  'Peach',
  'Pepper,_bell',
  'Potato',
  'Raspberry',
  'Soybean',
  'Squash',
  'Strawberry',
  'Tomato',
];

export type UncertaintyPresentationKind =
  | 'baseline_no_threshold'
  | 'accepted_experimental'
  | 'uncertain';

export interface ResolvedUncertaintyPresentation {
  kind: UncertaintyPresentationKind;
  mode: 'disabled' | 'experimental';
  abstained: boolean;
  suppressDiagnosis: boolean;
  threshold: number | null;
  scoreStatus: 'valid' | 'missing' | 'invalid';
  sanitizedConfidence: number | null;
  decision: string;
  reason: string;
  headline: string;
  message: string;
  supportedPlants: string[];
  supportedClassCount: number;
}

export function isValidProbabilityScore(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1;
}

export function formatPlantName(raw: string): string {
  return raw.replace(/_+/g, ' ').replace(/\s*,\s*/g, ', ').trim();
}

export function resolveImageUncertaintyPresentation(
  response: ImagePredictResponse,
  schemaPolicy?: ImageUncertaintyPolicySchema | null,
): ResolvedUncertaintyPresentation {
  const rawConf: unknown = response.prediction.confidence;
  const scoreStatus: 'valid' | 'missing' | 'invalid' =
    rawConf === null || rawConf === undefined
      ? 'missing'
      : isValidProbabilityScore(rawConf)
        ? 'valid'
        : 'invalid';
  const sanitizedConfidence = scoreStatus === 'valid' ? (rawConf as number) : null;

  const uncertainty = response.uncertainty ?? null;
  const supportedPlants =
    uncertainty?.supported_plants && uncertainty.supported_plants.length > 0
      ? uncertainty.supported_plants
      : schemaPolicy?.supported_plants && schemaPolicy.supported_plants.length > 0
        ? schemaPolicy.supported_plants
        : [...DEFAULT_SUPPORTED_PLANTS];
  const supportedClassCount =
    uncertainty?.supported_class_count ?? schemaPolicy?.supported_class_count ?? 38;

  const schemaExpectsExperimental = schemaPolicy?.experimental_enabled === true;
  const responseUsesExperimental =
    uncertainty?.mode === 'experimental' || uncertainty?.policy_active === true;

  // Consistency guard: schema indicates experimental mode enabled, but response omitted
  // uncertainty metadata or reported disabled -> fail closed to uncertain presentation.
  if (schemaExpectsExperimental && !responseUsesExperimental) {
    return {
      kind: 'uncertain',
      mode: 'experimental',
      abstained: true,
      suppressDiagnosis: true,
      threshold: QUALIFIED_GLOBAL_THRESHOLD,
      scoreStatus,
      sanitizedConfidence,
      decision: 'abstained_invalid_score',
      reason: 'inconsistent_policy_state',
      headline: 'Uncertain — Policy Verification Mismatch',
      message:
        'Experimental uncertainty mode is active in backend configuration, but this response '
        + 'lacked matching uncertainty evaluation metadata. Diagnosis withheld for safety.',
      supportedPlants,
      supportedClassCount,
    };
  }

  // Default disabled mode: preserve existing no-threshold display behavior verbatim.
  if (!responseUsesExperimental) {
    return {
      kind: 'baseline_no_threshold',
      mode: 'disabled',
      abstained: false,
      suppressDiagnosis: false,
      threshold: null,
      scoreStatus,
      sanitizedConfidence,
      decision: uncertainty?.decision ?? 'not_evaluated',
      reason: uncertainty?.reason ?? 'policy_disabled_by_default',
      headline: 'Completed',
      message:
        uncertainty?.message
        ?? 'Experimental uncertainty thresholding is disabled by default. Raw uncalibrated model output is shown without abstention.',
      supportedPlants,
      supportedClassCount,
    };
  }

  // Experimental mode active: enforce strict client-side consistency checks.
  const rawThreshold: unknown = uncertainty?.threshold;
  const thresholdValid =
    typeof rawThreshold === 'number'
    && Number.isFinite(rawThreshold)
    && rawThreshold >= 0
    && rawThreshold <= 1
    && Math.abs(rawThreshold - QUALIFIED_GLOBAL_THRESHOLD) <= 1e-12;

  if (!thresholdValid) {
    return {
      kind: 'uncertain',
      mode: 'experimental',
      abstained: true,
      suppressDiagnosis: true,
      threshold: QUALIFIED_GLOBAL_THRESHOLD,
      scoreStatus,
      sanitizedConfidence,
      decision: 'abstained_invalid_score',
      reason: 'invalid_policy_threshold',
      headline: 'Uncertain — Invalid Policy Threshold',
      message:
        'Result withheld because the experimental policy threshold was missing or incompatible '
        + 'with the qualified global threshold (0.20). No definitive disease diagnosis is issued.',
      supportedPlants,
      supportedClassCount,
    };
  }

  const threshold = rawThreshold as number;

  if (uncertainty?.abstained === true || uncertainty?.suppress_diagnosis === true) {
    const isScoreProblem =
      scoreStatus !== 'valid' || uncertainty.decision === 'abstained_invalid_score';
    return {
      kind: 'uncertain',
      mode: 'experimental',
      abstained: true,
      suppressDiagnosis: true,
      threshold,
      scoreStatus,
      sanitizedConfidence: isScoreProblem && scoreStatus !== 'valid' ? null : sanitizedConfidence,
      decision: uncertainty.decision,
      reason: uncertainty.reason,
      headline: isScoreProblem
        ? 'Uncertain — Score Unavailable or Invalid'
        : 'Uncertain — Low Confidence',
      message: uncertainty.message,
      supportedPlants,
      supportedClassCount,
    };
  }

  if (scoreStatus === 'missing') {
    return {
      kind: 'uncertain',
      mode: 'experimental',
      abstained: true,
      suppressDiagnosis: true,
      threshold,
      scoreStatus: 'missing',
      sanitizedConfidence: null,
      decision: 'abstained_invalid_score',
      reason: 'inconsistent_missing_score',
      headline: 'Uncertain — Score Unavailable',
      message:
        'Result withheld: model returned no raw confidence score. No definitive plant disease '
        + 'diagnosis is issued.',
      supportedPlants,
      supportedClassCount,
    };
  }

  if (scoreStatus === 'invalid') {
    return {
      kind: 'uncertain',
      mode: 'experimental',
      abstained: true,
      suppressDiagnosis: true,
      threshold,
      scoreStatus: 'invalid',
      sanitizedConfidence: null,
      decision: 'abstained_invalid_score',
      reason: 'inconsistent_invalid_score',
      headline: 'Uncertain — Invalid Score',
      message:
        'Result withheld: raw model score was malformed, non-finite, or outside [0, 1]. '
        + 'No definitive plant disease diagnosis is issued.',
      supportedPlants,
      supportedClassCount,
    };
  }

  if ((sanitizedConfidence as number) < threshold) {
    return {
      kind: 'uncertain',
      mode: 'experimental',
      abstained: true,
      suppressDiagnosis: true,
      threshold,
      scoreStatus: 'valid',
      sanitizedConfidence,
      decision: 'abstained_low_confidence',
      reason: 'inconsistent_below_threshold',
      headline: 'Uncertain — Low Confidence',
      message:
        `Uncertain result: raw score (${(sanitizedConfidence as number).toFixed(4)}) is below `
        + `the experimental global threshold (${threshold.toFixed(2)}). No definitive disease `
        + 'diagnosis is issued.',
      supportedPlants,
      supportedClassCount,
    };
  }

  if (uncertainty?.decision !== 'accepted_prediction') {
    return {
      kind: 'uncertain',
      mode: 'experimental',
      abstained: true,
      suppressDiagnosis: true,
      threshold,
      scoreStatus: 'valid',
      sanitizedConfidence,
      decision: 'abstained_invalid_score',
      reason: 'inconsistent_backend_decision',
      headline: 'Uncertain — Decision Verification Mismatch',
      message:
        'Result withheld because the backend uncertainty decision did not confirm acceptance. '
        + 'No definitive disease diagnosis is issued.',
      supportedPlants,
      supportedClassCount,
    };
  }

  return {
    kind: 'accepted_experimental',
    mode: 'experimental',
    abstained: false,
    suppressDiagnosis: false,
    threshold,
    scoreStatus: 'valid',
    sanitizedConfidence,
    decision: 'accepted_prediction',
    reason: uncertainty.reason,
    headline: 'Experimental Prediction',
    message: uncertainty.message,
    supportedPlants,
    supportedClassCount,
  };
}

export function buildImageExportPayload(
  response: ImagePredictResponse,
  presentation: ResolvedUncertaintyPresentation,
): Record<string, unknown> {
  // User-facing exports keep uncertainty metadata, raw numeric score, threshold,
  // and non-diagnostic metadata only. When diagnosis is suppressed (abstained),
  // ALL predicted class/plant/disease/healthy/raw_backend_* fields are withheld
  // so abstained exports never leak a suppressed diagnosis. The raw diagnostic API
  // response (response.prediction) remains untouched internally.
  const baseFields: Record<string, unknown> = {
    uncertainty_policy_mode: presentation.mode,
    uncertainty_decision: presentation.decision,
    uncertainty_abstained: presentation.abstained,
    uncertainty_threshold: presentation.threshold,
    uncertainty_reason: presentation.reason,
    diagnosis_suppressed: presentation.suppressDiagnosis,
    production_activation_authorized: false,
    score_status: presentation.scoreStatus,
    confidence_raw: presentation.sanitizedConfidence,
    image_format: response.image_info.format,
    image_dimensions: `${response.image_info.width}x${response.image_info.height}`,
    upload_size_bytes: response.image_info.size_bytes,
    model_name: response.model_name,
    elapsed_ms: response.elapsed_ms,
  };

  if (presentation.suppressDiagnosis) {
    return baseFields;
  }

  return {
    class_id: response.prediction.class_id,
    class_name: response.prediction.class_name,
    plant: response.prediction.plant,
    disease: response.prediction.disease,
    is_healthy: response.prediction.is_healthy,
    ...baseFields,
  };
}
