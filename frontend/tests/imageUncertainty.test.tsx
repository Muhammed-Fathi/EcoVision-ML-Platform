/**
 * Focused A5.1 CP03 frontend tests for bounded uncertainty presentation,
 * backend/frontend consistency guards, zero diagnosis bypass, and disclosures.
 */
import { fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../src/App';
import type { ImagePredictResponse, ImageUncertaintyPolicySchema } from '../src/types/api';
import {
  buildImageExportPayload,
  DEFAULT_SUPPORTED_PLANTS,
  resolveImageUncertaintyPresentation,
} from '../src/utils/imageUncertainty';
import { HISTORY_STORAGE_KEY } from '../src/utils/predictionHistory';

function jsonResponse(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function makeBaseSchema(policy?: Partial<ImageUncertaintyPolicySchema>) {
  return {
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
        policy_schema_version: null,
        binding_errors: [],
        supported_plants: [...DEFAULT_SUPPORTED_PLANTS],
        supported_class_count: 38,
        validation_summary: null,
        scientific_disclosures: [],
        ...policy,
      } satisfies ImageUncertaintyPolicySchema,
    },
  };
}

function makePredictionResponse(
  confidence: unknown,
  uncertaintyOverrides?: Partial<NonNullable<ImagePredictResponse['uncertainty']>> | null,
): ImagePredictResponse {
  return {
    project: 'images',
    model_name: 'RandomForestClassifier',
    n: 1,
    prediction: {
      class_id: 0,
      class_name: 'Apple___Apple_scab',
      label: 'Apple | Apple scab',
      plant: 'Apple',
      disease: 'Apple scab',
      is_healthy: false,
      confidence: confidence as number | null,
    },
    predictions: [],
    image_info: { format: 'PNG', width: 64, height: 64, size_bytes: 256 },
    preprocessing: {
      image_size: [64, 64],
      color_mode: 'RGB',
      feature_extraction: 'hog_color_texture',
      feature_dimension: 1808,
    },
    confidence_note: 'Raw uncalibrated probabilities.',
    field_limitation: 'Laboratory PlantVillage only.',
    artifact_sha256: 'fa520eff',
    elapsed_ms: 850,
    timing_note: 'Includes load.',
    uncertainty:
      uncertaintyOverrides === null
        ? null
        : {
            mode: 'experimental',
            policy_active: true,
            production_activation_authorized: false,
            candidate_policy_file_enabled: false,
            threshold: 0.2,
            decision: 'abstained_low_confidence',
            abstained: true,
            suppress_diagnosis: true,
            score_status: 'valid',
            reason: 'score_below_threshold',
            message:
              'Uncertain result: raw score (0.1456) is below the experimental global threshold (0.20). No definitive disease diagnosis is issued.',
            supported_plants: [...DEFAULT_SUPPORTED_PLANTS],
            supported_class_count: 38,
            policy_binding_sha256: '1fe59346',
            policy_schema_version: 'a5.1-uncertainty-policy-v1',
            validation_summary: null,
            ...uncertaintyOverrides,
          },
  };
}

function stubScannerFetch(
  schemaPolicy: Partial<ImageUncertaintyPolicySchema> | undefined,
  predictResp: ImagePredictResponse,
) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url === '/api/v1/models/images/schema') {
        return jsonResponse(makeBaseSchema(schemaPolicy));
      }
      if (url === '/api/v1/datasets/images/examples') {
        return jsonResponse({
          project: 'images',
          source_file: 'results/images/demo_examples.json',
          count: 0,
          examples: [],
          notes: [],
        });
      }
      if (url === '/api/v1/predict/images') {
        return jsonResponse(predictResp);
      }
      return jsonResponse({ error: { code: 'NOT_FOUND', message: url } }, 404);
    }),
  );
}

describe('A5.1 CP03 Image Uncertainty Presentation', () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('handles disabled, below-threshold, equality, above-threshold, invalid scores, and backend mismatches', () => {
    // 1. Default disabled mode preserves unthresholded output.
    const disabledResp = makePredictionResponse(0.1456, {
      mode: 'disabled',
      policy_active: false,
      threshold: null,
      decision: 'not_evaluated',
      abstained: false,
      suppress_diagnosis: false,
      reason: 'policy_disabled_by_default',
    });
    const disabledPres = resolveImageUncertaintyPresentation(disabledResp);
    expect(disabledPres.kind).toBe('baseline_no_threshold');
    expect(disabledPres.abstained).toBe(false);
    expect(buildImageExportPayload(disabledResp, disabledPres)).toMatchObject({
      class_name: 'Apple___Apple_scab',
      uncertainty_policy_mode: 'disabled',
      uncertainty_abstained: false,
    });

    // 2. Experimental below threshold (0.1456 < 0.20).
    const lowResp = makePredictionResponse(0.1456);
    const lowPres = resolveImageUncertaintyPresentation(lowResp);
    expect(lowPres.kind).toBe('uncertain');
    expect(lowPres.abstained).toBe(true);
    expect(lowPres.suppressDiagnosis).toBe(true);
    const lowExport = buildImageExportPayload(lowResp, lowPres);
    expect(lowExport.uncertainty_abstained).toBe(true);
    expect(lowExport.uncertainty_decision).toBe('abstained_low_confidence');
    expect(lowExport.uncertainty_threshold).toBe(0.2);
    expect(lowExport.confidence_raw).toBe(0.1456);
    expect(lowExport.score_status).toBe('valid');
    expect(lowExport.diagnosis_suppressed).toBe(true);
    expect(lowExport.production_activation_authorized).toBe(false);
    expect(lowExport.model_name).toBe('RandomForestClassifier');
    expect(lowExport.class_id).toBeUndefined();
    expect(lowExport.class_name).toBeUndefined();
    expect(lowExport.plant).toBeUndefined();
    expect(lowExport.disease).toBeUndefined();
    expect(lowExport.is_healthy).toBeUndefined();
    expect(lowExport.raw_backend_class_id).toBeUndefined();
    expect(lowExport.raw_backend_class_name).toBeUndefined();
    expect(lowExport.raw_backend_plant).toBeUndefined();
    expect(lowExport.raw_backend_disease).toBeUndefined();
    expect(lowExport.raw_backend_is_healthy).toBeUndefined();
    expect(JSON.stringify(lowExport)).not.toMatch(/Apple___Apple_scab|Apple scab/i);
    // Underlying diagnostic API object remains untouched internally.
    expect(lowResp.prediction.class_name).toBe('Apple___Apple_scab');

    // 3. Exact threshold equality (0.20) accepted in experimental mode.
    const eqResp = makePredictionResponse(0.2, {
      decision: 'accepted_prediction',
      abstained: false,
      suppress_diagnosis: false,
      reason: 'score_at_or_above_threshold',
      message: 'Accepted under experimental threshold 0.20.',
    });
    expect(resolveImageUncertaintyPresentation(eqResp).kind).toBe('accepted_experimental');

    // 4. Above threshold (0.72) accepted in experimental mode.
    const hiResp = makePredictionResponse(0.72, {
      decision: 'accepted_prediction',
      abstained: false,
      suppress_diagnosis: false,
      reason: 'score_at_or_above_threshold',
    });
    expect(resolveImageUncertaintyPresentation(hiResp).kind).toBe('accepted_experimental');

    // 5. Missing/malformed/NaN/infinite/out-of-range scores fail closed even if backend claims accepted.
    for (const bad of [null, undefined, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -0.01, 1.01, '0.9', true]) {
      const badResp = makePredictionResponse(bad, {
        decision: 'accepted_prediction',
        abstained: false,
        suppress_diagnosis: false,
      });
      const pres = resolveImageUncertaintyPresentation(badResp);
      expect(pres.kind, String(bad)).toBe('uncertain');
      expect(pres.abstained, String(bad)).toBe(true);
      expect(pres.sanitizedConfidence, String(bad)).toBeNull();
    }

    // 6. Backend inconsistency guard: backend claims accepted below 0.20 -> client overrides to uncertain.
    const inconsistentLow = makePredictionResponse(0.15, {
      decision: 'accepted_prediction',
      abstained: false,
      suppress_diagnosis: false,
    });
    expect(resolveImageUncertaintyPresentation(inconsistentLow).kind).toBe('uncertain');

    // 7. Schema expects experimental mode, response omits uncertainty -> fail closed to uncertain.
    const schemaExp = makeBaseSchema({
      mode: 'experimental',
      experimental_enabled: true,
      policy_active: true,
      binding_valid: true,
      status: 'EXPERIMENTAL_ACTIVE',
      threshold: 0.2,
    }).extra.uncertainty_policy;
    expect(
      resolveImageUncertaintyPresentation(makePredictionResponse(0.9, null), schemaExp).kind,
    ).toBe('uncertain');
  });

  it('withholds diagnosis, badges, labels, recommendations, and history leaks when abstained', async () => {
    stubScannerFetch(
      {
        mode: 'experimental',
        experimental_enabled: true,
        policy_active: true,
        binding_valid: true,
        status: 'EXPERIMENTAL_ACTIVE',
        threshold: 0.2,
      },
      makePredictionResponse(0.1456),
    );

    const { container } = render(
      <MemoryRouter initialEntries={['/plant-disease']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByTestId('experimental-mode-badge')).toHaveTextContent('0.20');

    const input = container.querySelector('#leaf-image-input') as HTMLInputElement;
    fireEvent.change(input, {
      target: { files: [new File([new Uint8Array(64)], 'leaf.png', { type: 'image/png' })] },
    });
    await userEvent.click(screen.getByRole('button', { name: /Predict Plant Disease/i }));

    const panel = await screen.findByTestId('image-uncertain-panel');
    expect(panel).toHaveTextContent(/Uncertain — Low Confidence/i);
    expect(panel).toHaveTextContent(/No Definitive Diagnosis/i);
    expect(screen.getByTestId('image-confidence-value')).toHaveTextContent('14.56%');

    // Ensure no disease diagnosis or Healthy/Diseased badge appears anywhere in the result aside.
    const aside = container.querySelector('main aside') as HTMLElement;
    expect(within(aside).queryByText('Predicted Plant')).not.toBeInTheDocument();
    expect(within(aside).queryByText('Apple scab')).not.toBeInTheDocument();
    expect(within(aside).queryByText('Apple___Apple_scab')).not.toBeInTheDocument();
    expect(within(aside).queryByText('Healthy')).not.toBeInTheDocument();
    expect(within(aside).queryByText('Diseased')).not.toBeInTheDocument();
    expect(aside.textContent?.toLowerCase()).not.toMatch(/fungicide|spray|apply/);
    expect(aside.textContent?.toLowerCase()).toContain('supported plants (14)');
    expect(aside.textContent?.toLowerCase()).toContain('out-of-distribution');

    // Verify local history also withheld all diagnosis, healthy/diseased, and raw_backend_* fields.
    const saved = JSON.parse(window.localStorage.getItem(HISTORY_STORAGE_KEY) || '[]');
    expect(saved).toHaveLength(1);
    expect(saved[0].headline).toBe('Uncertain (Abstained)');
    expect(saved[0].detail).not.toContain('Apple');
    expect(saved[0].exportData.diagnosis_suppressed).toBe(true);
    expect(saved[0].exportData.uncertainty_abstained).toBe(true);
    expect(saved[0].exportData.uncertainty_decision).toBe('abstained_low_confidence');
    expect(saved[0].exportData.confidence_raw).toBe(0.1456);
    expect(saved[0].exportData.class_name).toBeUndefined();
    expect(saved[0].exportData.plant).toBeUndefined();
    expect(saved[0].exportData.disease).toBeUndefined();
    expect(saved[0].exportData.is_healthy).toBeUndefined();
    expect(saved[0].exportData.raw_backend_class_name).toBeUndefined();
    expect(saved[0].exportData.raw_backend_class_id).toBeUndefined();
    expect(saved[0].exportData.raw_backend_plant).toBeUndefined();
    expect(saved[0].exportData.raw_backend_disease).toBeUndefined();
    expect(saved[0].exportData.raw_backend_is_healthy).toBeUndefined();
    expect(JSON.stringify(saved[0].exportData)).not.toMatch(/Apple___Apple_scab|Apple scab/i);
  });

  it('shows experimental caveat banner on exact 0.20 equality and disables prediction on invalid binding', async () => {
    stubScannerFetch(
      {
        mode: 'experimental',
        experimental_enabled: true,
        policy_active: true,
        binding_valid: true,
        status: 'EXPERIMENTAL_ACTIVE',
        threshold: 0.2,
      },
      makePredictionResponse(0.2, {
        decision: 'accepted_prediction',
        abstained: false,
        suppress_diagnosis: false,
        reason: 'score_at_or_above_threshold',
        message: 'Accepted under experimental threshold 0.20.',
      }),
    );

    const { container, unmount } = render(
      <MemoryRouter initialEntries={['/plant-disease']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    await screen.findByTestId('experimental-mode-badge');
    const input = container.querySelector('#leaf-image-input') as HTMLInputElement;
    fireEvent.change(input, {
      target: { files: [new File([new Uint8Array(64)], 'leaf.png', { type: 'image/png' })] },
    });
    await userEvent.click(screen.getByRole('button', { name: /Predict Plant Disease/i }));
    const banner = await screen.findByTestId('image-experimental-banner');
    expect(banner).toHaveTextContent(/NOT guaranteed correct/i);
    expect(banner).toHaveTextContent(/260 of 3,163/i);
    expect(screen.getByTestId('image-confidence-value')).toHaveTextContent('20.00%');

    // Expand scientific validation limitations panel & verify CP02 disclosures.
    await userEvent.click(
      screen.getByRole('button', { name: /Supported Plant Scope & Validation Limitations/i }),
    );
    expect(screen.getByText('80.92%')).toBeInTheDocument();
    expect(screen.getByText('91.78%')).toBeInTheDocument();
    expect(screen.getByText(/74\.62% \/ 25\.38%/)).toBeInTheDocument();
    expect(screen.getByText(/Apple scab 0\/8/i)).toBeInTheDocument();
    expect(screen.getByText(/Corn NLB 82\.81%/i)).toBeInTheDocument();
    unmount();

    // Invalid policy binding disables Predict button safely.
    stubScannerFetch(
      {
        mode: 'experimental',
        experimental_enabled: true,
        policy_active: false,
        binding_valid: false,
        status: 'INVALID_POLICY_BINDING',
        threshold: null,
        binding_errors: ['Model SHA-256 mismatch.'],
      },
      makePredictionResponse(0.9),
    );
    const invalidRender = render(
      <MemoryRouter initialEntries={['/plant-disease']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByTestId('image-policy-invalid-banner')).toHaveTextContent(
      /Model SHA-256 mismatch/i,
    );
    const input2 = invalidRender.container.querySelector('#leaf-image-input') as HTMLInputElement;
    fireEvent.change(input2, {
      target: { files: [new File([new Uint8Array(64)], 'leaf.png', { type: 'image/png' })] },
    });
    expect(screen.getByRole('button', { name: /Predict Plant Disease/i })).toBeDisabled();
  });
});
