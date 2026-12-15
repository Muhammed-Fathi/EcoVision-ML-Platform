export type ProjectId = 'regression' | 'classification' | 'images';

export interface ApiErrorEnvelope {
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
}

export interface HealthLiveResponse {
  status: string;
  service: string;
  api_version: string;
}

export interface ProjectReadiness {
  project: ProjectId;
  ready: boolean;
  status: string;
  model_exists: boolean;
  metadata_exists: boolean;
  metadata_valid: boolean;
  expected_sha256: string;
  actual_sha256: string | null;
  sha256_match: boolean;
  expected_size_bytes: number;
  actual_size_bytes: number | null;
  size_match: boolean;
  artifact_path: string;
  metadata_path: string;
  model_name: string | null;
  model_class: string | null;
  task_type: string | null;
  verified_at_utc: string | null;
  verification_duration_ms: number | null;
  errors: string[];
}

export interface HealthReadyResponse {
  status: string;
  ready: boolean;
  api_version: string;
  inference_loading_mode: string;
  max_concurrent_inferences: number;
  projects: Record<ProjectId, ProjectReadiness>;
}

export interface FigureAsset {
  asset_id: string;
  filename: string;
  url: string;
  size_bytes: number;
  media_type: string;
}

export interface ModelListItem {
  project: ProjectId;
  phase: string;
  title: string;
  task_type: string;
  model_name: string;
  model_class: string;
  ready: boolean;
  artifact_status: string;
  required_model_families: number;
  evaluated_model_families: number;
  selection_metric: string;
  artifact_path: string;
  artifact_sha256_expected: string;
  artifact_size_bytes_expected: number;
  headline_validation_metrics: Record<string, number | string | null>;
  headline_test_metrics: Record<string, number | string | null>;
}

export interface ModelsListResponse {
  total_projects: number;
  total_required_model_families: number;
  total_evaluated_model_families: number;
  models: ModelListItem[];
}

export interface ModelDetailResponse {
  project: ProjectId;
  phase: string;
  title: string;
  task_type: string;
  model_name: string;
  model_class: string;
  model_library: string;
  random_state: number | null;
  target: string;
  trained_at: string | null;
  training_source_revision: string | null;
  artifact_publication_revision: string | null;
  dataset_manifest: string | null;
  readiness: ProjectReadiness;
  required_model_families: number;
  evaluated_model_families: number;
  selection_metric: string;
  notes: string | null;
  limitations: string[];
  figures: FigureAsset[];
}

export interface ContinuousFeatureSpec {
  name: string;
  unit?: string;
  description?: string;
  range?: [number, number];
}

export interface ClassificationSchemaResponse {
  project: 'classification';
  task_type: string;
  model_name: string;
  input_schema: {
    user_facing?: {
      description?: string;
      continuous_features?: ContinuousFeatureSpec[];
      wilderness_area?: {
        description?: string;
        choices?: Record<string, string>;
      };
      soil_type?: {
        description?: string;
        choices?: Record<string, string>;
      };
      conversion?: string;
      examples?: ClassificationPredictRequest[];
    };
    continuous_feature_ranges?: Record<string, [number, number]>;
  };
  output_schema: Record<string, unknown>;
  extra: {
    feature_names?: string[];
    class_names?: string[];
    class_label_map?: Record<string, string>;
    range_guidance_note?: string;
  };
}

export interface RegressionSchemaResponse {
  project: 'regression';
  task_type: string;
  model_name: string;
  input_schema: Record<string, unknown>;
  output_schema: Record<string, unknown>;
  extra: {
    engineered_feature_names?: string[];
    stations?: string[];
    wind_directions?: Array<string | null>;
    history_hours?: number;
    timezone?: string;
    horizon_hours?: number;
    target_definition?: string;
    ui_guidance?: string[];
  };
}

export interface ImagesSchemaResponse {
  project: 'images';
  task_type: string;
  model_name: string;
  input_schema: {
    image_size?: number[];
    color_mode?: string;
    feature_extraction?: string;
    feature_dimension?: number;
  };
  output_schema: Record<string, unknown>;
  extra: {
    class_names?: string[];
    class_label_map?: Record<string, string>;
    class_details?: Record<string, { class_id?: number; plant?: string; disease?: string; is_healthy?: boolean }>;
    has_predict_proba?: boolean;
    confidence_policy?: string;
    api_limits?: {
      max_upload_bytes: number;
      max_upload_mib: number;
      max_image_pixels: number;
      allowed_formats: string[];
      multipart_field_name: string;
    };
    inference_limits?: Record<string, unknown>;
    field_limitation?: string;
    uncertainty_policy?: ImageUncertaintyPolicySchema;
  };
}

export interface ModelMetricsResponse {
  project: ProjectId;
  model_name: string;
  selection_metric: string;
  validation: Record<string, number | string | null>;
  test: Record<string, number | string | null>;
  additional_populations: Record<string, unknown>;
  reference_baselines: Record<string, Record<string, unknown>>;
  cross_check: {
    matches_comparison_csv: boolean;
    comparison_file: string;
    checks?: Record<string, boolean>;
    precision_notes?: string[];
  };
  limitations: string[];
}

export interface ModelComparisonResponse {
  project: ProjectId;
  phase: string;
  required_model_families: number;
  evaluated_model_families: number;
  selected_model: string;
  selection_metric: string;
  models: Array<Record<string, unknown>>;
  reference_baselines: Array<Record<string, unknown>>;
  source_file: string;
  notes: string[];
}

export interface DatasetListItem {
  project: ProjectId;
  phase: string;
  dataset_name: string;
  source_url: string;
  license: string | null;
  record_count_before: number | null;
  record_count_after: number | null;
  train_count: number | null;
  validation_count: number | null;
  test_count: number | null;
  split_strategy: string | null;
}

export interface DatasetsListResponse {
  total_datasets: number;
  datasets: DatasetListItem[];
}

export interface DatasetDetailResponse {
  project: ProjectId;
  phase: string;
  dataset_name: string;
  source_url: string;
  license: string | null;
  attribution: Record<string, unknown>;
  acquisition: Record<string, unknown>;
  counts: {
    record_count_before: number | null;
    record_count_after: number | null;
    train_count: number | null;
    validation_count: number | null;
    test_count: number | null;
    total_count: number | null;
  };
  preprocessing_summary: unknown[];
  split_strategy: string | null;
  manifest_summary: Record<string, unknown>;
  limitations: string[];
  figures: FigureAsset[];
}

export interface DatasetQualityResponse {
  project: ProjectId;
  source_file: string;
  dataset_name: string;
  source_url: string;
  record_count_before: number | null;
  record_count_after: number | null;
  missing_values_before: Record<string, unknown> | number | null;
  missing_values_after: Record<string, unknown> | number | null;
  duplicate_count_before: Record<string, unknown> | number | null;
  duplicate_count_after: Record<string, unknown> | number | null;
  steps: Array<string | Record<string, unknown>>;
  notes: unknown;
  details: Record<string, unknown>;
}

export interface DatasetSplitsResponse {
  project: ProjectId;
  source_file: string;
  strategy: string | null;
  random_state: number | null;
  train_count: number | null;
  validation_count: number | null;
  test_count: number | null;
  total_count: number | null;
  details: Record<string, unknown>;
  grouping_audit_summary?: Record<string, unknown> | null;
}

export interface RegressionHistoryItem {
  timestamp: string;
  pm25: number | null;
  pm10: number | null;
}

export interface RegressionPredictRequest {
  station: string;
  timestamp: string;
  pm25: number | null;
  pm10: number | null;
  so2: number | null;
  no2: number | null;
  co: number | null;
  o3: number | null;
  temp: number | null;
  pres: number | null;
  dewp: number | null;
  rain: number | null;
  wspm: number | null;
  wd: string | null;
  history: RegressionHistoryItem[];
}

export interface RegressionPredictResponse {
  project: 'regression';
  model_name: string;
  station: string;
  issuance_timestamp: string;
  forecast_timestamp: string;
  timezone: string;
  horizon_hours: number;
  prediction: number;
  predictions: number[];
  units: string;
  n: number;
  history_hours_used: number;
  artifact_sha256: string;
  elapsed_ms: number;
  timing_note: string;
}

export interface RegressionExampleItem {
  example_id: string;
  station: string;
  timestamp: string;
  history_length: number;
  input: RegressionPredictRequest;
  reference_prediction_ug_m3?: number | null;
  observed_pm25_next_hour_ug_m3?: number | null;
}

export interface ClassificationPredictRequest {
  Elevation: number;
  Aspect: number;
  Slope: number;
  Horizontal_Distance_To_Hydrology: number;
  Vertical_Distance_To_Hydrology: number;
  Horizontal_Distance_To_Roadways: number;
  Hillshade_9am: number;
  Hillshade_Noon: number;
  Hillshade_3pm: number;
  Horizontal_Distance_To_Fire_Points: number;
  Wilderness_Area: number | string;
  Soil_Type: number | string;
}

export interface ClassificationValidationInfo {
  encoding_used: string;
  encoder: string;
  encoded_feature_count: number;
  continuous_ranges_source: string;
  wilderness_area_id: number;
  wilderness_area_name: string;
  soil_type_id: number;
  soil_type_name: string;
}

export interface ClassificationPredictResponse {
  project: 'classification';
  model_name: string;
  predicted_class_id: number | null;
  predicted_label: string;
  predictions: string[];
  n: number;
  probabilities: Record<string, number> | null;
  probabilities_note: string;
  validation: ClassificationValidationInfo;
  artifact_sha256: string;
  elapsed_ms: number;
  timing_note: string;
}

export interface ClassificationExampleItem {
  example_id: string;
  wilderness_area_name: string | null;
  soil_type_name: string | null;
  input: ClassificationPredictRequest;
}

export interface ImagePredictionItem {
  class_id: number | null;
  class_name: string | null;
  label: string;
  plant: string | null;
  disease: string | null;
  is_healthy: boolean | null;
  confidence: number | null;
}

export interface ImageUncertaintyValidationSummary {
  selected_threshold: number;
  total_validation_count: number;
  baseline_validation_accuracy: number;
  accepted_count: number;
  abstained_count: number;
  accepted_correct: number;
  accepted_incorrect: number;
  coverage: number;
  abstention_rate: number;
  accepted_subset_accuracy: number;
  selective_risk: number;
}

export interface ImageUncertaintyAssessment {
  mode: 'disabled' | 'experimental';
  policy_active: boolean;
  production_activation_authorized: false;
  candidate_policy_file_enabled: boolean | null;
  threshold: number | null;
  decision:
    | 'not_evaluated'
    | 'accepted_prediction'
    | 'abstained_low_confidence'
    | 'abstained_invalid_score';
  abstained: boolean;
  suppress_diagnosis: boolean;
  score_status: 'valid' | 'missing' | 'invalid';
  reason: string;
  message: string;
  supported_plants: string[];
  supported_class_count: number;
  policy_binding_sha256: string | null;
  policy_schema_version: string | null;
  validation_summary: ImageUncertaintyValidationSummary | null;
}

export interface ImageUncertaintyPolicySchema {
  mode: 'disabled' | 'experimental';
  experimental_enabled: boolean;
  policy_active: boolean;
  binding_valid: boolean;
  status: 'DISABLED_BY_DEFAULT' | 'EXPERIMENTAL_ACTIVE' | 'INVALID_POLICY_BINDING';
  production_activation_authorized: false;
  candidate_policy_file_enabled: boolean | null;
  threshold: number | null;
  candidate_threshold: number;
  policy_binding_sha256: string | null;
  policy_schema_version: string | null;
  binding_errors: string[];
  supported_plants: string[];
  supported_class_count: number;
  validation_summary: ImageUncertaintyValidationSummary | null;
  scientific_disclosures: string[];
}

export interface ImagePredictResponse {
  project: 'images';
  model_name: string;
  prediction: ImagePredictionItem;
  predictions: ImagePredictionItem[];
  n: number;
  image_info: {
    format: string;
    width: number;
    height: number;
    size_bytes: number;
  };
  preprocessing: {
    image_size: number[];
    color_mode: string;
    feature_extraction: string;
    feature_dimension: number;
  };
  confidence_note: string;
  field_limitation: string;
  artifact_sha256: string;
  elapsed_ms: number;
  timing_note: string;
  uncertainty?: ImageUncertaintyAssessment | null;
}

export interface ImageExampleItem {
  example_id: string;
  relative_path: string;
  reference_predicted_class_name: string;
  reference_confidence: number | null;
  image_available_locally: boolean;
  reference_prediction_detail?: ImagePredictionItem;
}

export interface DatasetExamplesResponse<T = Record<string, unknown>> {
  project: ProjectId;
  source_file: string;
  count: number;
  examples: T[];
  notes: string[];
}

export type DatasetSplitLabel = 'train' | 'validation' | 'test' | 'unknown';

export interface LocalImageClassSummary {
  class_name: string;
  plant: string;
  disease: string;
  label: string;
  is_healthy: boolean;
  count: number;
}

export interface LocalPlantGroupSummary {
  plant: string;
  count: number;
  classes: LocalImageClassSummary[];
}

export interface LocalImageDatasetStatus {
  dataset: 'images';
  dataset_name: string;
  enabled: boolean;
  configured: boolean;
  available: boolean;
  reason: string;
  config_env_var: string;
  message: string;
  total_records: number;
  plant_count: number;
  class_count: number;
  splits_summary: Record<string, number>;
  split_manifest_loaded: boolean;
  plants: LocalPlantGroupSummary[];
  browser_note: string;
}

export interface LocalImageRecordSummary {
  record_id: string;
  filename: string;
  display_label: string;
  class_name: string;
  plant: string;
  disease: string;
  is_healthy: boolean;
  split: DatasetSplitLabel;
  thumbnail_url: string;
}

export interface LocalImageRecordsPage {
  items: LocalImageRecordSummary[];
  offset: number;
  limit: number;
  total: number;
  has_more: boolean;
  plant_filter: string | null;
  class_filter: string | null;
  split_filter: DatasetSplitLabel | null;
}

export interface LocalImageRecordDetail {
  record: LocalImageRecordSummary;
  position_in_scope: number;
  total_in_scope: number;
  prev_record_id: string | null;
  next_record_id: string | null;
}

export interface LocalImagePredictResponse {
  source: {
    type: 'local_dataset';
    dataset_name: string;
    record_id: string;
    display_label: string;
    split: DatasetSplitLabel;
    split_note: string;
  };
  ground_truth: {
    class_name: string;
    plant: string;
    disease: string;
    label: string;
    is_healthy: boolean;
  };
  evaluation: {
    status: 'evaluated_match' | 'evaluated_mismatch' | 'withheld_abstained' | 'unavailable';
    correct: boolean | null;
    note: string;
  };
  prediction_response: ImagePredictResponse;
}

export interface LocalAirQualityStationInfo {
  station: string;
  total_rows: number;
  valid_sequence_count: number;
  observed_target_count: number;
  first_valid_timestamp: string | null;
  last_valid_timestamp: string | null;
  split_counts: Record<string, number>;
}

export interface LocalAirQualityStatus {
  dataset: 'regression';
  dataset_name: string;
  enabled: boolean;
  configured: boolean;
  available: boolean;
  reason: string;
  config_env_var: string;
  message: string;
  station_count: number;
  stations: LocalAirQualityStationInfo[];
  split_boundaries_loaded: boolean;
  historical_only_note: string;
}

export interface LocalAirQualitySequenceResponse {
  source_type: 'local_dataset';
  dataset_name: string;
  record_id: string;
  station: string;
  issuance_timestamp: string;
  target_timestamp: string;
  split: DatasetSplitLabel;
  split_note: string;
  actual_next_hour_pm25: number | null;
  has_observed_target: boolean;
  prev_timestamp: string | null;
  next_timestamp: string | null;
  input: RegressionPredictRequest;
}

export interface LocalForestClassCount {
  class_id: number;
  label: string;
  count: number;
}

export interface LocalForestDatasetStatus {
  dataset: 'classification';
  dataset_name: string;
  enabled: boolean;
  configured: boolean;
  available: boolean;
  reason: string;
  config_env_var: string;
  message: string;
  total_records: number;
  class_counts: LocalForestClassCount[];
  split_note: string;
}

export interface LocalForestRecordResponse {
  source_type: 'local_dataset';
  dataset_name: string;
  record_id: number;
  split: DatasetSplitLabel;
  split_note: string;
  position_in_scope: number;
  total_in_scope: number;
  prev_record_id: number | null;
  next_record_id: number | null;
  cover_type_filter: number | null;
  ground_truth: {
    class_id: number;
    label: string;
  };
  input: ClassificationPredictRequest;
}
