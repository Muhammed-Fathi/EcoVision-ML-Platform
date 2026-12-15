/**
 * Automated UI tests for EcoVision React frontend (A4-UX05).
 * Note: Mocked fetch responses are used ONLY inside these isolated unit tests.
 */
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../src/App';
import { StatusBadge } from '../src/components/StatusBadge';

function jsonResponse(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const SOIL_CHOICES = Object.fromEntries(
  Array.from({ length: 40 }, (_, i) => [String(i + 1), `Test Soil Type ${i + 1}`]),
);

const MOCK_FIXTURES: Record<string, unknown> = {
  '/api/v1/health/ready': {
    status: 'ready',
    ready: true,
    api_version: '1.0.0',
    inference_loading_mode: 'per_request_joblib_load',
    max_concurrent_inferences: 1,
    projects: {
      regression: { project: 'regression', ready: true, status: 'ready' },
      classification: { project: 'classification', ready: true, status: 'ready' },
      images: { project: 'images', ready: true, status: 'ready' },
    },
  },
  '/api/v1/models': {
    total_projects: 3,
    total_required_model_families: 15,
    total_evaluated_model_families: 15,
    models: [
      {
        project: 'regression',
        phase: 'A1',
        title: 'Air Pollution Forecasting',
        task_type: 'regression',
        model_name: 'Random Forest',
        model_class: 'RandomForestRegressor',
        ready: true,
        artifact_status: 'ready',
        required_model_families: 6,
        evaluated_model_families: 6,
        selection_metric: 'validation RMSE',
        artifact_path: 'models/regression/best_model.joblib',
        artifact_sha256_expected: 'abc',
        artifact_size_bytes_expected: 100,
        headline_validation_metrics: { RMSE: 19.98, R2: 0.9403 },
        headline_test_metrics: { RMSE: 20.12, R2: 0.953 },
      },
      {
        project: 'classification',
        phase: 'A2',
        title: 'Forest Cover Classification',
        task_type: 'multiclass_classification',
        model_name: 'HistGradientBoosting',
        model_class: 'Pipeline',
        ready: true,
        artifact_status: 'ready',
        required_model_families: 6,
        evaluated_model_families: 6,
        selection_metric: 'validation macro_f1',
        artifact_path: 'models/classification/best_model.joblib',
        artifact_sha256_expected: 'def',
        artifact_size_bytes_expected: 100,
        headline_validation_metrics: { accuracy: 0.9458, macro_f1: 0.9315 },
        headline_test_metrics: { accuracy: 0.9469, macro_f1: 0.9332 },
      },
      {
        project: 'images',
        phase: 'A3',
        title: 'Plant Disease Detection',
        task_type: 'image_classification',
        model_name: 'RandomForestClassifier',
        model_class: 'RandomForestClassifier',
        ready: true,
        artifact_status: 'ready',
        required_model_families: 3,
        evaluated_model_families: 3,
        selection_metric: 'validation macro_f1',
        artifact_path: 'models/images/best_model.joblib',
        artifact_sha256_expected: 'ghi',
        artifact_size_bytes_expected: 100,
        headline_validation_metrics: { accuracy: 0.8092, macro_f1: 0.7109 },
        headline_test_metrics: { accuracy: 0.7986, macro_f1: 0.7046 },
      },
    ],
  },
  '/api/v1/datasets': {
    total_datasets: 3,
    datasets: [
      {
        project: 'regression',
        phase: 'A1',
        dataset_name: 'Beijing Multi-Site Air-Quality Data',
        source_url: 'https://archive.ics.uci.edu/dataset/501',
        license: 'CC BY 4.0',
        record_count_before: 420768,
        record_count_after: 410000,
        train_count: 286840,
        validation_count: 61449,
        test_count: 61711,
        split_strategy: 'chronological',
      },
      {
        project: 'classification',
        phase: 'A2',
        dataset_name: 'UCI Covertype',
        source_url: 'https://archive.ics.uci.edu/dataset/31',
        license: 'CC BY 4.0',
        record_count_before: 581012,
        record_count_after: 581012,
        train_count: 406708,
        validation_count: 87152,
        test_count: 87152,
        split_strategy: 'stratified_group',
      },
      {
        project: 'images',
        phase: 'A3',
        dataset_name: 'PlantVillage',
        source_url: 'https://github.com/spMohanty/PlantVillage-Dataset.git',
        license: 'CC BY-SA 3.0',
        record_count_before: 54305,
        record_count_after: 54284,
        train_count: 38513,
        validation_count: 4239,
        test_count: 11532,
        split_strategy: 'leaf_group_aware',
      },
    ],
  },
  '/api/v1/models/regression/schema': {
    project: 'regression',
    task_type: 'regression',
    model_name: 'Random Forest',
    input_schema: {},
    output_schema: {},
    extra: {
      stations: ['Aotizhongxin', 'Nongzhanguan'],
      wind_directions: ['N', 'SE', null],
      history_hours: 168,
    },
  },
  '/api/v1/datasets/regression/examples': {
    project: 'regression',
    source_file: 'results/regression/demo_inputs.json',
    count: 1,
    notes: [],
    examples: [
      {
        example_id: 'reg_demo_1',
        station: 'Aotizhongxin',
        timestamp: '2015-06-01 12:00:00',
        history_length: 168,
        reference_prediction_ug_m3: 127.09,
        observed_pm25_next_hour_ug_m3: 125.0,
        input: {
          station: 'Aotizhongxin',
          timestamp: '2015-06-01 12:00:00',
          pm25: 129,
          pm10: 213,
          so2: 2,
          no2: 48,
          co: 1200,
          o3: 150,
          temp: 29.3,
          pres: 996.9,
          dewp: 18.1,
          rain: 0,
          wspm: 2.2,
          wd: 'SE',
          history: Array.from({ length: 168 }, (_, i) => ({
            timestamp: `2015-05-25 ${String(i % 24).padStart(2, '0')}:00:00`,
            pm25: 80 + (i % 10),
            pm10: 120,
          })),
        },
      },
    ],
  },
  '/api/v1/models/classification/schema': {
    project: 'classification',
    task_type: 'multiclass_classification',
    model_name: 'HistGradientBoosting',
    input_schema: {
      user_facing: {
        continuous_features: [
          { name: 'Elevation', unit: 'meters', range: [1859, 3858] },
          { name: 'Aspect', unit: 'degrees', range: [0, 360] },
          { name: 'Slope', unit: 'degrees', range: [0, 66] },
          { name: 'Horizontal_Distance_To_Hydrology', unit: 'm', range: [0, 1397] },
          { name: 'Vertical_Distance_To_Hydrology', unit: 'm', range: [-173, 601] },
          { name: 'Horizontal_Distance_To_Roadways', unit: 'm', range: [0, 7117] },
          { name: 'Hillshade_9am', unit: 'index', range: [0, 254] },
          { name: 'Hillshade_Noon', unit: 'index', range: [0, 254] },
          { name: 'Hillshade_3pm', unit: 'index', range: [0, 254] },
          { name: 'Horizontal_Distance_To_Fire_Points', unit: 'm', range: [0, 7173] },
        ],
        wilderness_area: {
          choices: {
            '1': 'Rawah Wilderness Area',
            '2': 'Neota Wilderness Area',
            '3': 'Comanche Peak Wilderness Area',
            '4': 'Cache la Poudre Wilderness Area',
          },
        },
        soil_type: { choices: SOIL_CHOICES },
      },
    },
    output_schema: {},
    extra: {},
  },
  '/api/v1/datasets/classification/examples': {
    project: 'classification',
    source_file: 'models/classification/metadata.json',
    count: 1,
    notes: [],
    examples: [
      {
        example_id: 'clf_demo_1',
        wilderness_area_name: 'Rawah Wilderness Area',
        soil_type_name: 'Test Soil Type 29',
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
      },
    ],
  },
  '/api/v1/models/images/schema': {
    project: 'images',
    task_type: 'image_classification',
    model_name: 'RandomForestClassifier',
    input_schema: { image_size: [64, 64], feature_dimension: 1808 },
    output_schema: {},
    extra: {
      field_limitation: 'Evaluated on laboratory PlantVillage images only.',
      api_limits: {
        max_upload_bytes: 1024 * 1024,
        max_upload_mib: 1,
        max_image_pixels: 40000000,
        allowed_formats: ['JPEG', 'PNG', 'WEBP', 'BMP', 'TIFF'],
        multipart_field_name: 'file',
      },
    },
  },
  '/api/v1/datasets/images/examples': {
    project: 'images',
    source_file: 'results/images/demo_examples.json',
    count: 1,
    notes: [],
    examples: [
      {
        example_id: 'img_demo_1',
        relative_path: 'Apple___Apple_scab/sample.JPG',
        reference_predicted_class_name: 'Apple___Apple_scab',
        reference_confidence: 0.1456,
        image_available_locally: false,
      },
    ],
  },
  '/api/v1/models/regression/comparison': {
    project: 'regression',
    phase: 'A1',
    required_model_families: 6,
    evaluated_model_families: 6,
    selected_model: 'Random Forest',
    selection_metric: 'validation RMSE',
    source_file: 'results/regression/model_comparison.csv',
    notes: ['Persistence is a reference baseline.'],
    models: Array.from({ length: 6 }, (_, i) => ({
      model_title: `Reg Model ${i + 1}`,
      validation_MAE: 10 + i,
      validation_RMSE: 20 + i,
      validation_R2: 0.9 - i * 0.02,
      test_MAE: 10 + i,
      test_MSE: 400 + i * 10,
      test_RMSE: 20 + i,
      test_R2: 0.95 - i * 0.02,
      is_best: i === 0,
    })),
    reference_baselines: [
      {
        model_title: 'Persistence (PM2.5 at t)',
        n_matched_records: 61238,
        test_MAE: 10.5,
        test_RMSE: 21.4,
        test_R2: 0.94,
      },
    ],
  },
  '/api/v1/models/regression/metrics': {
    project: 'regression',
    model_name: 'Random Forest',
    selection_metric: 'validation RMSE',
    validation: { MAE: 9.75, MSE: 399.25, RMSE: 19.98, R2: 0.9403 },
    test: { MAE: 10.14, MSE: 404.79, RMSE: 20.12, R2: 0.953 },
    additional_populations: {},
    reference_baselines: {},
    cross_check: { matches_comparison_csv: true, comparison_file: 'results/regression/model_comparison.csv' },
    limitations: ['Historical data only.'],
  },
  '/api/v1/models/regression': {
    project: 'regression',
    phase: 'A1',
    title: 'Air Pollution Forecasting',
    task_type: 'regression',
    model_name: 'Random Forest',
    model_class: 'RandomForestRegressor',
    model_library: 'scikit-learn',
    random_state: 42,
    target: 'pm25_next_hour',
    trained_at: null,
    training_source_revision: '202171f7af48fa2db262b103b079ffec9bf576d6',
    artifact_publication_revision: null,
    dataset_manifest: null,
    readiness: { project: 'regression', ready: true, status: 'ready' },
    required_model_families: 6,
    evaluated_model_families: 6,
    selection_metric: 'validation RMSE',
    notes: null,
    limitations: ['A1 limitation note.'],
    figures: [],
  },
  '/api/v1/datasets/regression': {
    project: 'regression',
    phase: 'A1',
    dataset_name: 'Beijing Multi-Site Air-Quality Data',
    source_url: 'https://archive.ics.uci.edu/dataset/501',
    license: 'CC BY 4.0',
    attribution: {
      dataset_citation: 'S. Chen. Beijing Multi-Site Air-Quality Data [Dataset]. UCI Machine Learning Repository, 2019.',
      paper_citation: 'Cautionary Tales on Air-Quality Improvement in Beijing',
      data_origin: 'Beijing Municipal Environmental Monitoring Center',
      license: 'CC BY 4.0',
      license_url: 'https://creativecommons.org/licenses/by/4.0/',
      license_source: 'https://archive.ics.uci.edu/dataset/501',
      license_verification: 'Confirmed by central review',
      attribution_requirement: 'Reuse with attribution to UCI Machine Learning Repository',
    },
    acquisition: {},
    counts: {
      record_count_before: 420768,
      record_count_after: 410000,
      train_count: 286840,
      validation_count: 61449,
      test_count: 61711,
      total_count: 410000,
    },
    preprocessing_summary: [],
    split_strategy: 'chronological',
    manifest_summary: {},
    limitations: ['Dataset limitation note.'],
    figures: [],
  },
  '/api/v1/datasets/regression/quality': {
    project: 'regression',
    source_file: 'results/regression/data_quality.json',
    dataset_name: 'Beijing Multi-Site Air-Quality Data',
    source_url: 'https://archive.ics.uci.edu/dataset/501',
    record_count_before: 420768,
    record_count_after: 410000,
    missing_values_before: { pm25: 8739 },
    missing_values_after: { pm25: 0 },
    duplicate_count_before: 0,
    duplicate_count_after: 0,
    steps: ['Drop invalid target rows'],
    notes: ['Quality verified'],
    details: {},
  },
  '/api/v1/datasets/regression/splits': {
    project: 'regression',
    source_file: 'results/regression/split_summary.json',
    strategy: 'chronological',
    random_state: 42,
    train_count: 286840,
    validation_count: 61449,
    test_count: 61711,
    total_count: 410000,
    details: {},
  },
};

function installFetchMock(overrides: Record<string, () => Response | Promise<Response>> = {}) {
  const fetchSpy = vi.fn(async (input: RequestInfo | URL) => {
    const url = typeof input === 'string' ? input : input.toString();
    if (overrides[url]) return overrides[url]();
    if (url in MOCK_FIXTURES) return jsonResponse(MOCK_FIXTURES[url]);
    return jsonResponse({ error: { code: 'NOT_FOUND', message: `Unhandled test mock URL ${url}` } }, 404);
  });
  vi.stubGlobal('fetch', fetchSpy);
  return fetchSpy;
}

describe('EcoVision Enterprise Frontend (A4-UX)', () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.setAttribute('data-theme', 'dark');
    installFetchMock();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders skeleton loading state initially and then Dashboard hero & KPIs from API', async () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(screen.getByRole('status')).toBeInTheDocument();
    expect(
      await screen.findByRole('heading', { name: 'Environmental Intelligence' }, { timeout: 10000 }),
    ).toBeInTheDocument();
    expect(screen.getByText('Random Forest')).toBeInTheDocument();
    expect(screen.getByText('HistGradientBoosting')).toBeInTheDocument();
    // Wait briefly for counters or check engine section labels present without academic clutter
    expect(screen.queryByText('Platform Scientific Scope & Qualifications')).not.toBeInTheDocument();
    expect(screen.getByText(/Three intelligent systems\. One unified workspace\./i)).toBeInTheDocument();
  });

  it('toggles dark and light theme and persists preference in localStorage', async () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    await screen.findByRole('heading', { name: 'Environmental Intelligence' });
    expect(document.documentElement.getAttribute('data-theme')).toBe('dark');

    await userEvent.click(screen.getByTestId('theme-toggle'));
    expect(document.documentElement.getAttribute('data-theme')).toBe('light');
    expect(window.localStorage.getItem('ecovision-theme')).toBe('light');

    await userEvent.click(screen.getByTestId('theme-toggle'));
    expect(document.documentElement.getAttribute('data-theme')).toBe('dark');
    expect(window.localStorage.getItem('ecovision-theme')).toBe('dark');
  });

  it('collapses desktop sidebar and persists preference', async () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    await screen.findByRole('heading', { name: 'Environmental Intelligence' });
    const sidebar = screen.getByTestId('desktop-sidebar');
    expect(sidebar).toHaveAttribute('data-collapsed', 'false');

    await userEvent.click(screen.getByRole('button', { name: /Collapse sidebar/i }));
    expect(sidebar).toHaveAttribute('data-collapsed', 'true');
    expect(window.localStorage.getItem('ecovision-sidebar-collapsed')).toBe('true');

    await userEvent.click(screen.getByRole('button', { name: /Expand sidebar/i }));
    expect(sidebar).toHaveAttribute('data-collapsed', 'false');
    expect(window.localStorage.getItem('ecovision-sidebar-collapsed')).toBe('false');
  });

  it('opens MethodologyDialog and CommandPalette via header & keyboard', async () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    await screen.findByRole('heading', { name: 'Environmental Intelligence' });

    await userEvent.click(screen.getByRole('button', { name: /Open methodology and scientific scope/i }));
    expect(screen.getByRole('dialog', { name: /Methodology and scientific scope/i })).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /Plant Disease/i }));
    expect(screen.getByText(/controlled laboratory leaf images/i)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Escape' });
    await waitFor(() => {
      expect(screen.queryByRole('dialog', { name: /Methodology and scientific scope/i })).not.toBeInTheDocument();
    });

    await userEvent.click(screen.getByRole('button', { name: /Open quick navigation/i }));
    expect(screen.getByRole('dialog', { name: /Quick navigation/i })).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText(/Search navigation and actions/i), 'Data Explorer');
    fireEvent.keyDown(window, { key: 'Enter' });
    expect(await screen.findByRole('heading', { name: 'Data Explorer' })).toBeInTheDocument();
  });

  it('shows explicit unavailable values when API returns null metrics (no hardcoded fallback)', async () => {
    installFetchMock({
      '/api/v1/models': () =>
        jsonResponse({
          total_projects: 1,
          total_required_model_families: 15,
          total_evaluated_model_families: 6,
          models: [
            {
              project: 'regression',
              phase: 'A1',
              title: 'Air Pollution Forecasting',
              task_type: 'regression',
              model_name: 'Random Forest',
              model_class: 'RandomForestRegressor',
              ready: true,
              artifact_status: 'ready',
              required_model_families: 6,
              evaluated_model_families: 6,
              selection_metric: 'validation RMSE',
              artifact_path: 'models/regression/best_model.joblib',
              artifact_sha256_expected: 'abc',
              artifact_size_bytes_expected: 100,
              headline_validation_metrics: {},
              headline_test_metrics: {},
            },
          ],
        }),
    });
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    const unavailableLabels = await screen.findAllByText('Unavailable');
    expect(unavailableLabels.length).toBeGreaterThanOrEqual(2);
  });

  it('renders structured API error envelope and supports retry', async () => {
    let calls = 0;
    installFetchMock({
      '/api/v1/models': () => {
        calls += 1;
        if (calls === 1) {
          return jsonResponse(
            { error: { code: 'ARTIFACT_UNAVAILABLE', message: 'Regression model missing on disk.' } },
            503,
          );
        }
        return jsonResponse(MOCK_FIXTURES['/api/v1/models']);
      },
    });
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByText('Regression model missing on disk.')).toBeInTheDocument();
    expect(screen.getByText(/503 ARTIFACT_UNAVAILABLE/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /Retry/i }));
    expect(await screen.findByRole('heading', { name: 'Environmental Intelligence' })).toBeInTheDocument();
  });

  it('supports sidebar navigation across routes, sortable leaderboard, and mobile drawer Escape', async () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    await screen.findByRole('heading', { name: 'Environmental Intelligence' });

    await userEvent.click(screen.getByRole('button', { name: /Open navigation menu/i }));
    expect(screen.getByRole('dialog', { name: /Mobile navigation/i })).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Escape' });
    await waitFor(() => {
      expect(screen.queryByRole('dialog', { name: /Mobile navigation/i })).not.toBeInTheDocument();
    });

    await userEvent.click(screen.getAllByRole('link', { name: /Model Analytics/i })[0]);
    expect(await screen.findByRole('heading', { name: 'Model Analytics' })).toBeInTheDocument();
    expect(screen.getByText(/Reference Baselines \(Separate from Model Count\)/i)).toBeInTheDocument();

    // Sort leaderboard by Test R²
    await userEvent.click(screen.getByRole('button', { name: /Test R²/i }));
    expect(screen.getByText('Reg Model 1')).toBeInTheDocument();

    await userEvent.click(screen.getAllByRole('link', { name: /Data Explorer/i })[0]);
    expect(await screen.findByRole('heading', { name: 'Data Explorer' })).toBeInTheDocument();
  });

  it('validates custom regression history on Air Quality Intelligence', async () => {
    render(
      <MemoryRouter initialEntries={['/air-quality']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByRole('heading', { name: 'Air Quality Intelligence' })).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /Custom Observation/i }));
    expect(screen.getByLabelText(/Monitoring Station/i)).toBeInTheDocument();
    await userEvent.type(
      screen.getByLabelText(/168-Hour Preceding History/i),
      'timestamp,pm25,pm10\n2015-06-01 11:00:00,10,20',
    );
    await userEvent.click(screen.getByRole('button', { name: /Validate History/i }));
    expect(screen.getByText(/Expected exactly 168 preceding hourly records/i)).toBeInTheDocument();
  });

  it('filters 40 searchable soil types and displays 4 wilderness areas on Forest Intelligence', async () => {
    render(
      <MemoryRouter initialEntries={['/forest-cover']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByRole('heading', { name: 'Forest Intelligence' })).toBeInTheDocument();
    const waSelect = screen.getByLabelText(/Wilderness Area/i) as HTMLSelectElement;
    expect(waSelect.options.length).toBe(4);
    expect(screen.getByText(/Showing 40 of 40 soil types/i)).toBeInTheDocument();
    await userEvent.type(screen.getByPlaceholderText(/Filter by ID or description/i), 'Type 29');
    expect(screen.getByText(/Showing 1 of 40 soil types/i)).toBeInTheDocument();
    const soilSelect = screen.getByRole('combobox', { name: /Select soil type/i }) as HTMLSelectElement;
    expect(soilSelect.options.length).toBe(1);
    expect(soilSelect.options[0].textContent).toContain('Test Soil Type 29');
  });

  it('validates images, renders null confidence honestly, and saves/clears local history', async () => {
    installFetchMock({
      '/api/v1/predict/images': () =>
        jsonResponse({
          project: 'images',
          model_name: 'LinearSVC-decision-only',
          n: 1,
          prediction: {
            class_id: 0,
            class_name: 'Apple___Apple_scab',
            label: 'Apple | Apple scab',
            plant: 'Apple',
            disease: 'Apple scab',
            is_healthy: false,
            confidence: null,
          },
          predictions: [],
          image_info: { format: 'PNG', width: 64, height: 64, size_bytes: 512 },
          preprocessing: {
            image_size: [64, 64],
            color_mode: 'RGB',
            feature_extraction: 'hog_color_texture',
            feature_dimension: 1808,
          },
          confidence_note: 'Decision scores are never converted into probabilities.',
          field_limitation: 'Laboratory PlantVillage only.',
          artifact_sha256: 'abc',
          elapsed_ms: 1200,
          timing_note: 'Includes per-request load.',
        }),
    });

    const { container } = render(
      <MemoryRouter initialEntries={['/plant-disease']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByRole('heading', { name: 'AI Plant Scanner' })).toBeInTheDocument();

    const input = container.querySelector('#leaf-image-input') as HTMLInputElement;
    fireEvent.change(input, { target: { files: [new File([], 'empty.png', { type: 'image/png' })] } });
    expect(await screen.findByText(/empty \(0 bytes\)/i)).toBeInTheDocument();

    fireEvent.change(input, {
      target: { files: [new File(['hello'], 'notes.txt', { type: 'text/plain' })] },
    });
    expect(await screen.findByText(/Unsupported file type/i)).toBeInTheDocument();

    fireEvent.change(input, {
      target: { files: [new File([new Uint8Array(1024 * 1024 + 10)], 'huge.png', { type: 'image/png' })] },
    });
    expect(await screen.findByText(/exceeds the upload limit/i)).toBeInTheDocument();

    fireEvent.change(input, {
      target: { files: [new File([new Uint8Array(128)], 'leaf.png', { type: 'image/png' })] },
    });
    await userEvent.click(screen.getByRole('button', { name: /Predict Plant Disease/i }));
    const conf = await screen.findByTestId('image-confidence-value');
    expect(conf).toHaveTextContent('Unavailable (null)');
    expect(screen.getByText(/no calibrated probability scores/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /JSON/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /CSV/i })).toBeInTheDocument();

    // Navigate back to Dashboard and verify local history populated & clearable
    await userEvent.click(screen.getAllByRole('link', { name: /Dashboard/i })[0]);
    expect(await screen.findByText('Score N/A')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /Clear history/i }));
    expect(await screen.findByText(/No completed predictions yet/i)).toBeInTheDocument();
  });

  it('renders integer 0 missing values and dict duplicates on Data Explorer', async () => {
    installFetchMock({
      '/api/v1/datasets/regression/quality': () =>
        jsonResponse({
          project: 'regression',
          source_file: 'results/regression/data_quality.json',
          dataset_name: 'Beijing Multi-Site Air-Quality Data',
          source_url: 'https://archive.ics.uci.edu/dataset/501',
          record_count_before: 420768,
          record_count_after: 410000,
          missing_values_before: 0,
          missing_values_after: 0,
          duplicate_count_before: { full_rows: 0, station_timestamp: 0 },
          duplicate_count_after: 0,
          steps: ['Verified 12 files'],
          notes: [],
          details: {},
        }),
    });
    render(
      <MemoryRouter initialEntries={['/datasets']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByText(/full_rows: 0 · station_timestamp: 0/i)).toBeInTheDocument();
    expect(screen.getByText(/Before: 0/i)).toBeInTheDocument();
  });

  it('renders structured attribution and scalar Covertype notes across dataset tabs (CP05-R1)', async () => {
    const baseDetail = MOCK_FIXTURES['/api/v1/datasets/regression'] as Record<string, unknown>;
    const baseQuality = MOCK_FIXTURES['/api/v1/datasets/regression/quality'] as Record<string, unknown>;
    const baseSplits = MOCK_FIXTURES['/api/v1/datasets/regression/splits'] as Record<string, unknown>;
    installFetchMock({
      '/api/v1/datasets/classification': () =>
        jsonResponse({
          ...baseDetail,
          project: 'classification',
          phase: 'A2',
          dataset_name: 'UCI Covertype',
          attribution: {
            source_url: 'https://archive.ics.uci.edu/dataset/31/covertype',
            doi: null,
            license: 'CC BY 4.0',
          },
        }),
      '/api/v1/datasets/classification/quality': () =>
        jsonResponse({
          ...baseQuality,
          project: 'classification',
          notes: 'Computed from the actual verified payload.',
        }),
      '/api/v1/datasets/classification/splits': () =>
        jsonResponse({ ...baseSplits, project: 'classification' }),
      '/api/v1/datasets/images': () =>
        jsonResponse({
          ...baseDetail,
          project: 'images',
          phase: 'A3',
          dataset_name: 'PlantVillage',
          attribution: {
            upstream_dataset_card_license: 'CC BY-SA 3.0',
            license_verification: { status: 'qualified' },
          },
        }),
      '/api/v1/datasets/images/quality': () =>
        jsonResponse({
          ...baseQuality,
          project: 'images',
          notes: ['No exhaustive physical-identity claim.'],
        }),
      '/api/v1/datasets/images/splits': () => jsonResponse({ ...baseSplits, project: 'images' }),
    });
    render(
      <MemoryRouter initialEntries={['/datasets']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    await screen.findByText('Beijing Multi-Site Air-Quality Data');
    await userEvent.click(
      screen.getByRole('button', { name: /Source Attribution, License & Quality Metadata/i }),
    );
    expect(await screen.findByText(/S\. Chen\. Beijing Multi-Site Air-Quality Data/)).toBeInTheDocument();
    expect(screen.getByText('Reuse with attribution to UCI Machine Learning Repository')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('tab', { name: /UCI Covertype/i }));
    expect(await screen.findByText('Computed from the actual verified payload.')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('tab', { name: /PlantVillage/i }));
    expect(await screen.findByText('No exhaustive physical-identity claim.')).toBeInTheDocument();
    expect(screen.getByText('{"status":"qualified"}')).toBeInTheDocument();
  });

  it('ignores stale in-flight image predictions and stops scanning overlay when user removes the image', async () => {
    let resolvePending!: (resp: Response) => void;
    installFetchMock({
      '/api/v1/predict/images': () =>
        new Promise<Response>((resolve) => {
          resolvePending = resolve;
        }),
    });

    const { container } = render(
      <MemoryRouter initialEntries={['/plant-disease']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    await screen.findByRole('heading', { name: 'AI Plant Scanner' });

    const input = container.querySelector('#leaf-image-input') as HTMLInputElement;
    fireEvent.change(input, {
      target: { files: [new File([new Uint8Array(64)], 'first.png', { type: 'image/png' })] },
    });
    await userEvent.click(screen.getByRole('button', { name: /Predict Plant Disease/i }));
    expect(screen.getByTestId('plant-scanning-overlay')).toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: /Remove/i }));
    expect(screen.queryByTestId('plant-scanning-overlay')).not.toBeInTheDocument();

    resolvePending(
      jsonResponse({
        project: 'images',
        model_name: 'RandomForestClassifier',
        n: 1,
        prediction: {
          class_id: 0,
          class_name: 'Stale___Result',
          label: 'Stale | Result',
          plant: 'Stale',
          disease: 'Result',
          is_healthy: false,
          confidence: 0.99,
        },
        predictions: [],
        image_info: { format: 'PNG', width: 64, height: 64, size_bytes: 64 },
        preprocessing: {
          image_size: [64, 64],
          color_mode: 'RGB',
          feature_extraction: 'hog_color_texture',
          feature_dimension: 1808,
        },
        confidence_note: 'raw',
        field_limitation: 'lab only',
        artifact_sha256: 'abc',
        elapsed_ms: 100,
        timing_note: 'note',
      }),
    );
    await waitFor(() => {
      expect(screen.queryByText('Stale___Result')).not.toBeInTheDocument();
      expect(screen.queryByText('99.00%')).not.toBeInTheDocument();
    });
  });

  it('shows Unavailable instead of 0 when any dataset record count is null on Dashboard', async () => {
    installFetchMock({
      '/api/v1/datasets': () =>
        jsonResponse({
          total_datasets: 2,
          datasets: [
            {
              project: 'regression',
              phase: 'A1',
              dataset_name: 'Beijing',
              source_url: 'https://example.com',
              license: 'CC BY 4.0',
              record_count_before: 420768,
              record_count_after: 410000,
              train_count: 100,
              validation_count: 20,
              test_count: 20,
              split_strategy: 'chronological',
            },
            {
              project: 'images',
              phase: 'A3',
              dataset_name: 'PlantVillage',
              source_url: 'https://example.com',
              license: 'CC BY-SA 3.0',
              record_count_before: null,
              record_count_after: null,
              train_count: null,
              validation_count: null,
              test_count: null,
              split_strategy: 'leaf_group_aware',
            },
          ],
        }),
    });
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByText('Dataset counts unavailable')).toBeInTheDocument();
  });

  it('keeps short StatusBadge labels non-wrapping and supports explicit wrap for long text (UX06 FIX-02)', () => {
    const { rerender } = render(<StatusBadge tone="success">Ready</StatusBadge>);
    const badge = screen.getByText('Ready');
    expect(badge.className).toContain('whitespace-nowrap');
    expect(badge.className).toContain('shrink-0');

    rerender(
      <StatusBadge tone="neutral" wrap>
        RandomForestClassifier (1808-d features)
      </StatusBadge>,
    );
    const wrapped = screen.getByText('RandomForestClassifier (1808-d features)');
    expect(wrapped.className).toContain('flex-wrap');
    expect(wrapped.className).not.toContain('whitespace-nowrap');
  });

  it('uses concise Dashboard engine titles while preserving full scientific titles (UX06 FIX-03)', async () => {
    installFetchMock({
      '/api/v1/models': () => {
        const base = MOCK_FIXTURES['/api/v1/models'] as {
          models: Array<Record<string, unknown>>;
        };
        return jsonResponse({
          ...base,
          models: base.models.map((m) =>
            m.project === 'regression'
              ? { ...m, title: 'Air Pollution Forecasting (Beijing Multi-Site)' }
              : m.project === 'images'
                ? { ...m, title: 'Plant Disease Image Classification (PlantVillage)' }
                : m,
          ),
        });
      },
    });
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(
      await screen.findByRole('heading', { level: 3, name: 'Air Quality Forecasting' }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', { level: 3, name: 'Forest Cover Classification' }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', { level: 3, name: 'Plant Disease Detection' }),
    ).toBeInTheDocument();
    expect(screen.getByText('Air Pollution Forecasting (Beijing Multi-Site)')).toBeInTheDocument();
    expect(
      screen.getByText('Plant Disease Image Classification (PlantVillage)'),
    ).toBeInTheDocument();
    expect(screen.getAllByText('Ready').every((el) => !el.className.includes('flex-wrap'))).toBe(true);
  });

  it('keeps Model Analytics Metric label intact and defaults regression error chart to zero-based axis (UX06 FIX-01/05)', async () => {
    installFetchMock();
    render(
      <MemoryRouter initialEntries={['/performance']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    await screen.findByRole('heading', { name: 'Model Analytics' });
    const metricLabel = screen.getByText('Metric');
    expect(metricLabel.className).toContain('whitespace-nowrap');
    expect(metricLabel.className).toContain('shrink-0');
    const regSelect = screen.getByLabelText('Metric');
    expect(regSelect.className).toContain('w-auto');

    expect(screen.getByText(/Zero-based vertical axis/i)).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /Zoom range/i }));
    expect(screen.getByText('Truncated axis')).toBeInTheDocument();
    expect(screen.getByText(/Axis truncated for narrow-range detail/i)).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /Zero-based axis/i }));
    expect(screen.queryByText('Truncated axis')).not.toBeInTheDocument();

    expect(
      screen.getByText(/Highlighted Test bar marks the validation-selected winner/i),
    ).toBeInTheDocument();
  });

  it('resets scroll to top on PUSH route transitions while preserving same-page state (UX06 FIX-04)', async () => {
    const scrollToSpy = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    installFetchMock();
    render(
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    await screen.findByRole('heading', { name: 'Environmental Intelligence' });
    scrollToSpy.mockClear();

    await userEvent.click(screen.getAllByRole('link', { name: /Model Analytics/i })[0]);
    await screen.findByRole('heading', { name: 'Model Analytics' });
    expect(scrollToSpy).toHaveBeenCalledWith({ top: 0, left: 0, behavior: 'auto' });
    scrollToSpy.mockRestore();
  });
});
