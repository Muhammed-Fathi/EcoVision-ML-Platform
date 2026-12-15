import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DatasetComparisonCard } from '../src/components/DatasetComparisonCard';
import { ToastProvider } from '../src/contexts/ToastContext';
import { WorkspaceContext } from '../src/contexts/WorkspaceContext';
import { AirQualityPage } from '../src/pages/AirQualityPage';
import { ForestCoverPage } from '../src/pages/ForestCoverPage';
import { PlantDiseasePage } from '../src/pages/PlantDiseasePage';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function renderWithProviders(ui: React.ReactElement) {
  return render(
    <MemoryRouter>
      <ToastProvider>
        <WorkspaceContext.Provider value={{ openMethodology: () => {} }}>
          {ui}
        </WorkspaceContext.Provider>
      </ToastProvider>
    </MemoryRouter>,
  );
}

describe('DatasetComparisonCard', () => {
  it('separates ground truth, shows unknown split, and refuses to score custom inputs', () => {
    render(
      <DatasetComparisonCard
        task="classification"
        sourceLabel="Custom Input"
        recordId="custom-input"
        split="unknown"
        predictionLabel="2: Lodgepole Pine"
        elapsedMs={42.5}
        hasGroundTruth={false}
        isCustomInput={true}
      />,
    );
    expect(screen.getByText(/Split: Unknown/i)).toBeInTheDocument();
    expect(screen.getByText(/No ground truth \(custom input\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Not Scored \(No Ground Truth\)/i)).toBeInTheDocument();
    expect(screen.queryByText(/Correct \(Single Sample\)/i)).not.toBeInTheDocument();
  });

  it('displays abstained status without definitive diagnosis evaluation', () => {
    render(
      <DatasetComparisonCard
        task="images"
        sourceLabel="PlantVillage (local)"
        recordId="abc123"
        split="test"
        actualLabel="Apple — Apple scab"
        predictionLabel="Uncertain (Abstained — no definitive diagnosis)"
        abstained={true}
        isCorrect={null}
        elapsedMs={310}
        hasGroundTruth={true}
      />,
    );
    expect(screen.getByText(/Split: Test/i)).toBeInTheDocument();
    expect(screen.getByText(/Withheld \(Abstained\)/i)).toBeInTheDocument();
    expect(screen.queryByText(/Correct \(Single Sample\)/i)).not.toBeInTheDocument();
  });

  it('computes absolute error for regression records with ground truth', () => {
    render(
      <DatasetComparisonCard
        task="regression"
        sourceLabel="Beijing PRSA (local)"
        recordId="Aotizhongxin:2015-12-20 06:00:00"
        split="train"
        predictionLabel="58.00 µg/m³"
        actualValue={50}
        predictedValue={58}
        unit="µg/m³"
        elapsedMs={120}
        hasGroundTruth={true}
      />,
    );
    expect(screen.getByText(/Abs Error: 8\.00 µg\/m³/i)).toBeInTheDocument();
  });
});

describe('CP04 Interactive Dataset Testing Pages', () => {
  it('PlantDiseasePage shows graceful unconfigured state without hardcoding drive paths', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/models/images/schema')) {
        return jsonResponse({
          project: 'images',
          task_type: 'image_classification',
          model_name: 'RandomForestClassifier',
          input_schema: { image_size: [64, 64], color_mode: 'RGB', feature_dimension: 1808 },
          output_schema: {},
          extra: {
            class_names: ['Apple___Apple_scab'],
            api_limits: {
              max_upload_bytes: 10485760,
              max_upload_mib: 10,
              max_image_pixels: 40000000,
              allowed_formats: ['JPEG', 'PNG'],
              multipart_field_name: 'file',
            },
            uncertainty_policy: {
              mode: 'disabled',
              experimental_enabled: false,
              policy_active: false,
              binding_valid: true,
              status: 'DISABLED_BY_DEFAULT',
              production_activation_authorized: false,
              candidate_policy_file_enabled: false,
              threshold: null,
              candidate_threshold: 0.2,
              policy_binding_sha256: null,
              policy_schema_version: 'cp02',
              binding_errors: [],
              supported_plants: ['Apple'],
              supported_class_count: 38,
              validation_summary: null,
              scientific_disclosures: [],
            },
          },
        });
      }
      if (url.endsWith('/datasets/images/examples')) {
        return jsonResponse({ project: 'images', source_file: 'demo.json', count: 0, examples: [], notes: [] });
      }
      if (url.endsWith('/local-datasets/images/status')) {
        return jsonResponse({
          dataset: 'images',
          dataset_name: 'PlantVillage (raw/color)',
          enabled: true,
          configured: false,
          available: false,
          reason: 'not_configured',
          config_env_var: 'ECOVISION_LOCAL_PLANT_DATASET_DIR',
          message: 'No local PlantVillage directory is configured.',
          total_records: 0,
          plant_count: 0,
          class_count: 0,
          splits_summary: {},
          split_manifest_loaded: false,
          plants: [],
          browser_note: 'Browsers cannot force a native OS file picker to open an arbitrary local directory.',
        });
      }
      return jsonResponse({ error: { code: 'NOT_FOUND', message: url } }, 404);
    });

    renderWithProviders(<PlantDiseasePage />);
    const browseTab = await screen.findByRole('tab', { name: /Browse Local Dataset/i });
    fireEvent.click(browseTab);

    expect(await screen.findByTestId('local-dataset-unavailable')).toBeInTheDocument();
    expect(screen.getByText(/ECOVISION_LOCAL_PLANT_DATASET_DIR/i)).toBeInTheDocument();
    expect(screen.getByText(/cannot force a native OS file picker/i)).toBeInTheDocument();
    expect(document.body.textContent).not.toContain('E:\\EcoVision-Local');

    // User can seamlessly return to custom upload mode.
    fireEvent.click(screen.getByRole('button', { name: /Switch to Upload Your Own Image/i }));
    expect(screen.getByText(/Drop a leaf photograph here to scan/i)).toBeInTheDocument();
  });

  it('PlantDiseasePage keeps abstention active for local dataset predictions', async () => {
    const recId = 'a'.repeat(24);
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/models/images/schema')) {
        return jsonResponse({
          project: 'images',
          task_type: 'image_classification',
          model_name: 'RandomForestClassifier',
          input_schema: { image_size: [64, 64], color_mode: 'RGB', feature_dimension: 1808 },
          output_schema: {},
          extra: {
            class_names: ['Apple___Apple_scab'],
            api_limits: {
              max_upload_bytes: 10485760,
              max_upload_mib: 10,
              max_image_pixels: 40000000,
              allowed_formats: ['JPEG', 'PNG'],
              multipart_field_name: 'file',
            },
            uncertainty_policy: {
              mode: 'experimental',
              experimental_enabled: true,
              policy_active: true,
              binding_valid: true,
              status: 'EXPERIMENTAL_ACTIVE',
              production_activation_authorized: false,
              candidate_policy_file_enabled: false,
              threshold: 0.2,
              candidate_threshold: 0.2,
              policy_binding_sha256: 'abc',
              policy_schema_version: 'cp02',
              binding_errors: [],
              supported_plants: ['Apple'],
              supported_class_count: 38,
              validation_summary: null,
              scientific_disclosures: [],
            },
          },
        });
      }
      if (url.endsWith('/datasets/images/examples')) {
        return jsonResponse({ project: 'images', source_file: 'demo.json', count: 0, examples: [], notes: [] });
      }
      if (url.endsWith('/local-datasets/images/status')) {
        return jsonResponse({
          dataset: 'images',
          dataset_name: 'PlantVillage (raw/color)',
          enabled: true,
          configured: true,
          available: true,
          reason: 'ready',
          config_env_var: 'ECOVISION_LOCAL_PLANT_DATASET_DIR',
          message: 'Ready',
          total_records: 1,
          plant_count: 1,
          class_count: 1,
          splits_summary: { train: 0, validation: 0, test: 1, unknown: 0 },
          split_manifest_loaded: true,
          plants: [
            {
              plant: 'Apple',
              count: 1,
              classes: [
                {
                  class_name: 'Apple___Apple_scab',
                  plant: 'Apple',
                  disease: 'Apple scab',
                  label: 'Apple — Apple scab',
                  is_healthy: false,
                  count: 1,
                },
              ],
            },
          ],
          browser_note: 'Localhost browser.',
        });
      }
      if (url.includes('/local-datasets/images/records?')) {
        return jsonResponse({
          items: [
            {
              record_id: recId,
              filename: '3334.JPG',
              display_label: 'Apple — Apple scab',
              class_name: 'Apple___Apple_scab',
              plant: 'Apple',
              disease: 'Apple scab',
              is_healthy: false,
              split: 'test',
              thumbnail_url: `/api/v1/local-datasets/images/records/${recId}/thumbnail`,
            },
          ],
          offset: 0,
          limit: 12,
          total: 1,
          has_more: false,
        });
      }
      if (url.includes(`/local-datasets/images/records/${recId}?`) || url.endsWith(`/local-datasets/images/records/${recId}`)) {
        return jsonResponse({
          record: {
            record_id: recId,
            filename: '3334.JPG',
            display_label: 'Apple — Apple scab',
            class_name: 'Apple___Apple_scab',
            plant: 'Apple',
            disease: 'Apple scab',
            is_healthy: false,
            split: 'test',
            thumbnail_url: `/api/v1/local-datasets/images/records/${recId}/thumbnail`,
          },
          position_in_scope: 0,
          total_in_scope: 1,
          prev_record_id: null,
          next_record_id: null,
        });
      }
      if (url.endsWith(`/local-datasets/images/records/${recId}/predict`)) {
        return jsonResponse({
          source: {
            type: 'local_dataset',
            dataset_name: 'PlantVillage (local)',
            record_id: recId,
            display_label: 'Apple___Apple_scab/3334.JPG',
            split: 'test',
            split_note: 'Verified from split_manifest.csv.',
          },
          ground_truth: {
            class_name: 'Apple___Apple_scab',
            plant: 'Apple',
            disease: 'Apple scab',
            label: 'Apple — Apple scab',
            is_healthy: false,
          },
          evaluation: {
            status: 'withheld_abstained',
            correct: null,
            note: 'Abstained.',
          },
          prediction_response: {
            project: 'images',
            model_name: 'RandomForestClassifier',
            prediction: {
              class_id: 0,
              class_name: 'Apple___Apple_scab',
              label: 'Apple — Apple scab',
              plant: 'Apple',
              disease: 'Apple scab',
              is_healthy: false,
              confidence: 0.1456,
            },
            predictions: [],
            n: 1,
            image_info: { format: 'JPEG', width: 256, height: 256, size_bytes: 12000 },
            preprocessing: { image_size: [64, 64], color_mode: 'RGB', feature_extraction: 'hog_color_texture', feature_dimension: 1808 },
            confidence_note: 'Raw score.',
            field_limitation: 'Lab only.',
            artifact_sha256: 'sha',
            elapsed_ms: 215,
            timing_note: 'Local.',
            uncertainty: {
              mode: 'experimental',
              policy_active: true,
              production_activation_authorized: false,
              candidate_policy_file_enabled: false,
              threshold: 0.2,
              decision: 'abstained_low_confidence',
              abstained: true,
              suppress_diagnosis: true,
              score_status: 'valid',
              reason: 'below_threshold',
              message: 'Score below 0.20 threshold; result withheld.',
              supported_plants: ['Apple'],
              supported_class_count: 38,
              policy_binding_sha256: 'abc',
              policy_schema_version: 'cp02',
              validation_summary: null,
            },
          },
        });
      }
      return jsonResponse({ error: { code: 'NOT_FOUND', message: url } }, 404);
    });

    renderWithProviders(<PlantDiseasePage />);
    fireEvent.click(await screen.findByRole('tab', { name: /Browse Local Dataset/i }));
    fireEvent.click(await screen.findByRole('button', { name: /Apple scab/i }));
    fireEvent.click(await screen.findByRole('button', { name: /Predict Selected Image/i }));

    expect(await screen.findByTestId('image-uncertain-panel')).toBeInTheDocument();
    expect(screen.getByTestId('dataset-comparison-card')).toHaveTextContent('Withheld (Abstained)');
    expect(screen.getByTestId('dataset-comparison-card')).toHaveTextContent('Split: Test');

    // Local dataset abstained export/history retains provenance & uncertainty metadata
    // but strictly suppresses all predicted and raw_backend_* diagnosis fields.
    const saved = JSON.parse(window.localStorage.getItem('ecovision-prediction-history-v1') || '[]');
    expect(saved).toHaveLength(1);
    expect(saved[0].headline).toBe('Uncertain (Abstained)');
    expect(saved[0].exportData.data_source).toBe('PlantVillage (local)');
    expect(saved[0].exportData.record_id).toBe(recId);
    expect(saved[0].exportData.split).toBe('test');
    expect(saved[0].exportData.evaluation_status).toBe('withheld_abstained');
    expect(saved[0].exportData.evaluation_correct).toBeNull();
    expect(saved[0].exportData.uncertainty_abstained).toBe(true);
    expect(saved[0].exportData.uncertainty_decision).toBe('abstained_low_confidence');
    expect(saved[0].exportData.confidence_raw).toBe(0.1456);
    expect(saved[0].exportData.diagnosis_suppressed).toBe(true);
    for (const forbidden of [
      'class_id',
      'class_name',
      'plant',
      'disease',
      'is_healthy',
      'raw_backend_class_id',
      'raw_backend_class_name',
      'raw_backend_plant',
      'raw_backend_disease',
      'raw_backend_is_healthy',
      'dataset_ground_truth_class',
    ]) {
      expect(saved[0].exportData[forbidden], forbidden).toBeUndefined();
    }
    expect(JSON.stringify(saved[0].exportData)).not.toMatch(/Apple___Apple_scab|Apple scab/i);
  });

  it('AirQualityPage provides template links and local historical browser unavailable fallback', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/models/regression/schema')) {
        return jsonResponse({
          project: 'regression',
          task_type: 'regression',
          model_name: 'Random Forest',
          input_schema: {},
          output_schema: {},
          extra: { stations: ['Aotizhongxin'], wind_directions: ['NW'], history_hours: 168 },
        });
      }
      if (url.endsWith('/datasets/regression/examples')) {
        return jsonResponse({ project: 'regression', source_file: 'demo.json', count: 0, examples: [], notes: [] });
      }
      if (url.endsWith('/local-datasets/regression/status')) {
        return jsonResponse({
          dataset: 'regression',
          dataset_name: 'Beijing Multi-Site Air Quality (PRSA)',
          enabled: true,
          configured: false,
          available: false,
          reason: 'not_configured',
          config_env_var: 'ECOVISION_LOCAL_AIR_QUALITY_DIR',
          message: 'Not configured.',
          station_count: 0,
          stations: [],
          split_boundaries_loaded: true,
          historical_only_note: 'Historical archive only.',
        });
      }
      return jsonResponse({ error: { code: 'NOT_FOUND', message: url } }, 404);
    });

    renderWithProviders(<AirQualityPage />);
    fireEvent.click(await screen.findByRole('button', { name: /Browse Local History/i }));
    expect(await screen.findByTestId('local-dataset-unavailable')).toBeInTheDocument();
    expect(screen.getByText(/ECOVISION_LOCAL_AIR_QUALITY_DIR/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Custom Observation/i }));
    expect(screen.getByRole('link', { name: /CSV Template/i })).toHaveAttribute(
      'href',
      '/api/v1/local-datasets/regression/templates/csv',
    );
    expect(screen.getByRole('link', { name: /JSON Template/i })).toHaveAttribute(
      'href',
      '/api/v1/local-datasets/regression/templates/json',
    );
  });

  it('ForestCoverPage populates local record, shows unknown split, and clears ground truth when edited', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/models/classification/schema')) {
        return jsonResponse({
          project: 'classification',
          task_type: 'classification',
          model_name: 'HistGradientBoosting',
          input_schema: {
            user_facing: {
              continuous_features: [],
              wilderness_area: { choices: { '1': 'Rawah Wilderness Area' } },
              soil_type: { choices: { '29': 'Como - Legault families' } },
            },
          },
          output_schema: {},
          extra: {},
        });
      }
      if (url.endsWith('/datasets/classification/examples')) {
        return jsonResponse({ project: 'classification', source_file: 'ex.json', count: 0, examples: [], notes: [] });
      }
      if (url.endsWith('/local-datasets/classification/status')) {
        return jsonResponse({
          dataset: 'classification',
          dataset_name: 'UCI Covertype',
          enabled: true,
          configured: true,
          available: true,
          reason: 'ready',
          config_env_var: 'ECOVISION_LOCAL_FOREST_DATA_PATH',
          message: 'Ready.',
          total_records: 1,
          class_counts: [{ class_id: 5, label: 'Aspen', count: 1 }],
          split_note: 'Split unknown.',
        });
      }
      if (url.endsWith('/local-datasets/classification/records/random')) {
        return jsonResponse({
          source_type: 'local_dataset',
          dataset_name: 'UCI Covertype (local)',
          record_id: 0,
          split: 'unknown',
          split_note: 'Split unknown.',
          position_in_scope: 0,
          total_in_scope: 1,
          prev_record_id: null,
          next_record_id: null,
          cover_type_filter: null,
          ground_truth: { class_id: 5, label: 'Aspen' },
          input: {
            Elevation: 2596,
            Aspect: 51,
            Slope: 3,
            Horizontal_Distance_To_Hydrology: 258,
            Vertical_Distance_To_Hydrology: 0,
            Horizontal_Distance_To_Roadways: 510,
            Hillshade_9am: 221,
            Hillshade_Noon: 232,
            Hillshade_3pm: 148,
            Horizontal_Distance_To_Fire_Points: 6279,
            Wilderness_Area: 1,
            Soil_Type: 29,
          },
        });
      }
      if (url.endsWith('/predict/classification')) {
        return jsonResponse({
          project: 'classification',
          model_name: 'HistGradientBoosting',
          predicted_class_id: 5,
          predicted_label: 'Aspen',
          predictions: ['Aspen'],
          n: 1,
          probabilities: { Aspen: 0.72 },
          probabilities_note: 'Raw.',
          validation: {
            encoding_used: '54',
            encoder: 'encode_user_record',
            encoded_feature_count: 54,
            continuous_ranges_source: 'meta',
            wilderness_area_id: 1,
            wilderness_area_name: 'Rawah Wilderness Area',
            soil_type_id: 29,
            soil_type_name: 'Como - Legault families',
          },
          artifact_sha256: 'sha',
          elapsed_ms: 55,
          timing_note: 'Local.',
        });
      }
      return jsonResponse({ error: { code: 'NOT_FOUND', message: url } }, 404);
    });

    renderWithProviders(<ForestCoverPage />);
    fireEvent.click(await screen.findByRole('button', { name: /Browse Local Covertype Dataset/i }));
    fireEvent.click(await screen.findByRole('button', { name: /Random \(All\)/i }));

    await waitFor(() => {
      expect((screen.getByLabelText(/Elevation/i) as HTMLInputElement).value).toBe('2596');
    });

    fireEvent.click(screen.getByRole('button', { name: /Predict Forest Cover/i }));
    const card = await screen.findByTestId('dataset-comparison-card');
    expect(card).toHaveTextContent('Split: Unknown');
    expect(card).toHaveTextContent('Correct (Single Sample)');

    // Editing Elevation clears the dataset ground-truth association immediately.
    fireEvent.change(screen.getByLabelText(/Elevation/i), { target: { value: '2700' } });
    fireEvent.click(screen.getByRole('button', { name: /Predict Forest Cover/i }));
    const cardAfterEdit = await screen.findByTestId('dataset-comparison-card');
    expect(cardAfterEdit).toHaveTextContent('Not Scored (No Ground Truth)');
  });
});
