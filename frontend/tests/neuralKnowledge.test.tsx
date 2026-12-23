/**
 * Isolated tests for the experimental neural-knowledge view (A6 CP04).
 * Every response below is a SIMULATED fixture used only inside these tests.
 */
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppRoutes } from '../src/App';
import type { NeuralPredictResponse, NeuralStatusResponse } from '../src/types/neuralKnowledge';
import {
  buildNeuralExportPayload,
  safeSourceUrl,
  safeThumbnailUrl,
  validateLeafFile,
} from '../src/utils/neuralKnowledge';
import { loadPredictionHistory } from '../src/utils/predictionHistory';

const STATUS_URL = '/api/v1/neural-knowledge/status';
const PREDICT_URL = '/api/v1/neural-knowledge/predict';
const CASE_ID = 'c'.repeat(64);
const MODEL_SHA = 'ab'.repeat(32);

const ok = { status: 'ok' as const, detail: 'ok (fixture)' };

const READY_STATUS: NeuralStatusResponse = {
  schema_version: '1.0',
  experimental: true,
  enabled: true,
  state: 'ready',
  can_predict: true,
  model_sha256: MODEL_SHA,
  score_type: 'softmax_uncalibrated',
  max_upload_bytes: 1024 * 1024,
  thumbnails_available: true,
  components: { model: ok, case_index: ok, policy: ok, facts: ok, attribution: ok },
  limitations: ['Fixture limitation.'],
};

const DISABLED_STATUS: NeuralStatusResponse = {
  ...READY_STATUS,
  enabled: false,
  state: 'disabled',
  can_predict: false,
  model_sha256: null,
  score_type: null,
};

const SUPPORTED: NeuralPredictResponse = {
  schema_version: '1.0',
  model_sha256: MODEL_SHA,
  decision: 'supported',
  prediction: {
    class_id: 0,
    class_name: 'Apple___Apple_scab',
    score: 0.9312,
    score_type: 'softmax_uncalibrated',
  },
  similar_cases: [
    {
      case_id: CASE_ID,
      class_id: 0,
      class_name: 'Apple___Apple_scab',
      cosine_similarity: 0.9123,
      thumbnail_url: `/api/v1/neural-knowledge/cases/${CASE_ID}`,
    },
  ],
  knowledge: {
    class_id: 0,
    class_name: 'Apple___Apple_scab',
    plant: 'Apple',
    condition: 'Apple scab',
    is_healthy: false,
    description: 'FIXTURE reference description.',
    typical_visual_signs: ['FIXTURE olive lesions'],
    sources: [
      { title: 'Fixture source', url: 'https://example.org/scab', publisher: 'Example' },
      { title: 'Unsafe source', url: 'javascript:alert(1)' },
    ],
  },
  explanation: {
    method: 'Grad-CAM',
    status: 'ok',
    overlay_png_base64: 'iVBORw0KGgo=',
    reason: null,
  },
  reasoning: { reasons: ['FIXTURE: neighbours agree.'], applied_rules: ['fixture_rule'] },
  limitations: ['Fixture limitation.'],
};

/** A deliberately non-compliant server: abstains but still sends diagnostic data. */
const LEAKY_UNCERTAIN: NeuralPredictResponse = {
  ...SUPPORTED,
  decision: 'uncertain',
  reasoning: { reasons: ['No supported result.'], applied_rules: [] },
};

function json(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), { status, headers: { 'Content-Type': 'application/json' } });
}

const PAGE_FIXTURES: Record<string, unknown> = {
  '/api/v1/health/ready': {
    status: 'ready',
    ready: true,
    api_version: '1.0.0',
    projects: Object.fromEntries(
      ['regression', 'classification', 'images'].map((p) => [p, { project: p, ready: true, status: 'ready' }]),
    ),
  },
  '/api/v1/models/images/schema': {
    project: 'images',
    task_type: 'image_classification',
    model_name: 'RandomForestClassifier',
    input_schema: { image_size: [64, 64], feature_dimension: 1808 },
    output_schema: {},
    extra: {
      api_limits: {
        max_upload_bytes: 1024 * 1024,
        allowed_formats: ['JPEG', 'PNG'],
        multipart_field_name: 'file',
      },
    },
  },
  '/api/v1/datasets/images/examples': { project: 'images', count: 0, notes: [], examples: [] },
};

type Handler = () => Response | Promise<Response>;

function installFetch(handlers: Record<string, Handler>) {
  const spy = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
    const url = String(input);
    if (handlers[url]) return handlers[url]();
    if (url in PAGE_FIXTURES) return json(PAGE_FIXTURES[url]);
    return json({ error: { code: 'NOT_FOUND', message: `Unmocked ${url}` } }, 404);
  });
  vi.stubGlobal('fetch', spy);
  return spy;
}

const urlsCalled = (spy: ReturnType<typeof installFetch>) => spy.mock.calls.map((call) => String(call[0]));

async function openNeuralView() {
  const view = render(
    <MemoryRouter initialEntries={['/plant-disease']}>
      <AppRoutes />
    </MemoryRouter>,
  );
  await screen.findByRole('heading', { name: 'AI Plant Scanner' });
  await userEvent.click(screen.getByRole('button', { name: /Neural knowledge/i }));
  await screen.findByTestId('neural-state');
  return view;
}

function chooseFile(container: HTMLElement, file = new File([new Uint8Array(64)], 'leaf.png', { type: 'image/png' })) {
  const input = container.querySelector('#neural-image-input') as HTMLInputElement;
  fireEvent.change(input, { target: { files: [file] } });
}

const runButton = () => screen.getByRole('button', { name: /Run Experimental Analysis/i });

describe('Neural knowledge view (experimental, opt-in)', () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('keeps the classical scanner as the default and only asks for neural status on demand', async () => {
    const spy = installFetch({ [STATUS_URL]: () => json(DISABLED_STATUS) });
    render(
      <MemoryRouter initialEntries={['/plant-disease']}>
        <AppRoutes />
      </MemoryRouter>,
    );
    expect(await screen.findByRole('button', { name: /Predict Plant Disease/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Classical model/i })).toHaveAttribute('aria-pressed', 'true');
    expect(urlsCalled(spy)).not.toContain(STATUS_URL);

    await userEvent.click(screen.getByRole('button', { name: /Neural knowledge/i }));
    expect(await screen.findByTestId('neural-state')).toHaveTextContent('Disabled');
    expect(screen.getByText(/ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true/)).toBeInTheDocument();
    expect(document.querySelector('#neural-image-input')).toBeNull();
    expect(screen.queryByRole('button', { name: /Predict Plant Disease/i })).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: /Classical model/i }));
    expect(await screen.findByRole('button', { name: /Predict Plant Disease/i })).toBeInTheDocument();
  });

  it('shows missing components honestly and offers no analysis', async () => {
    installFetch({
      [STATUS_URL]: () =>
        json({
          ...DISABLED_STATUS,
          enabled: true,
          state: 'missing',
          components: {
            ...READY_STATUS.components,
            model: { status: 'missing', detail: 'The neural model runtime module is not installed.' },
          },
        }),
    });
    await openNeuralView();
    expect(screen.getByTestId('neural-state')).toHaveTextContent('Not installed');
    expect(screen.getByText(/runtime module is not installed/)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Run Experimental Analysis/i })).not.toBeInTheDocument();
  });

  it('renders a supported result with evidence, sourced facts and attribution', async () => {
    const spy = installFetch({ [STATUS_URL]: () => json(READY_STATUS), [PREDICT_URL]: () => json(SUPPORTED) });
    const { container } = await openNeuralView();
    chooseFile(container);
    await userEvent.click(runButton());

    const result = await screen.findByTestId('neural-result');
    expect(screen.getByTestId('neural-decision')).toHaveTextContent('Supported · Experimental');
    expect(within(result).getByText('Softmax score (uncalibrated)')).toBeInTheDocument();
    expect(screen.getByTestId('neural-score')).toHaveTextContent('93.12%');
    expect(within(result).getByRole('img', { name: /Training case: Apple · Apple scab/ })).toHaveAttribute(
      'src',
      `/api/v1/neural-knowledge/cases/${CASE_ID}`,
    );
    expect(within(result).getByText(/None of this was observed in your image/)).toBeInTheDocument();
    expect(within(result).getByRole('link', { name: 'Fixture source' })).toHaveAttribute(
      'href',
      'https://example.org/scab',
    );
    expect(within(result).queryByRole('link', { name: 'Unsafe source' })).not.toBeInTheDocument();
    expect(within(result).getByRole('img', { name: /Grad-CAM attribution overlay/ })).toHaveAttribute(
      'src',
      'data:image/png;base64,iVBORw0KGgo=',
    );

    const predictCall = spy.mock.calls.find((call) => String(call[0]) === PREDICT_URL)!;
    expect((predictCall[1]!.body as FormData).has('image')).toBe(true);
    const [entry] = loadPredictionHistory();
    expect(entry.title).toBe('Neural Knowledge (Experimental)');
    expect(entry.detail).toBe('Apple · Apple scab');
  });

  it('never renders or stores diagnostic data for a withheld result, even if the server sends it', async () => {
    installFetch({ [STATUS_URL]: () => json(READY_STATUS), [PREDICT_URL]: () => json(LEAKY_UNCERTAIN) });
    const { container } = await openNeuralView();
    chooseFile(container);
    await userEvent.click(runButton());

    expect(await screen.findByTestId('neural-withheld-panel')).toHaveTextContent('Uncertain');
    const result = screen.getByTestId('neural-result');
    expect(result).not.toHaveTextContent(/apple|scab|93\.12|olive/i);
    expect(within(result).queryByRole('img')).not.toBeInTheDocument();
    expect(screen.queryByTestId('neural-score')).not.toBeInTheDocument();

    const history = JSON.stringify(loadPredictionHistory());
    expect(history).toContain('Withheld');
    expect(history).not.toMatch(/apple|scab|0\.9312|0\.9123/i);
    expect(JSON.stringify(buildNeuralExportPayload(LEAKY_UNCERTAIN, 5))).not.toMatch(/apple|scab|class_id|score/i);
  });

  it('drops the in-flight result when the image is cleared', async () => {
    let resolve!: (response: Response) => void;
    installFetch({
      [STATUS_URL]: () => json(READY_STATUS),
      [PREDICT_URL]: () => new Promise<Response>((r) => (resolve = r)),
    });
    const { container } = await openNeuralView();
    chooseFile(container);
    await userEvent.click(runButton());
    expect(screen.getByText('Analyzing leaf image...')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Clear' }));
    resolve(json(SUPPORTED));
    await waitFor(() => expect(screen.queryByText('Analyzing leaf image...')).not.toBeInTheDocument());
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.queryByTestId('neural-result')).not.toBeInTheDocument();
    expect(loadPredictionHistory()).toHaveLength(0);
  });

  it('clears the previous result when a new image is chosen and reports server errors', async () => {
    let calls = 0;
    installFetch({
      [STATUS_URL]: () => json(READY_STATUS),
      [PREDICT_URL]: () =>
        ++calls === 1
          ? json(SUPPORTED)
          : json({ error: { code: 'NEURAL_KNOWLEDGE_INFERENCE_FAILED', message: 'Neural inference failed.' } }, 503),
    });
    const { container } = await openNeuralView();
    chooseFile(container);
    await userEvent.click(runButton());
    await screen.findByTestId('neural-result');

    chooseFile(container, new File([new Uint8Array(32)], 'second.png', { type: 'image/png' }));
    expect(screen.queryByTestId('neural-result')).not.toBeInTheDocument();
    await userEvent.click(runButton());
    expect(await screen.findByText('503 NEURAL_KNOWLEDGE_INFERENCE_FAILED')).toBeInTheDocument();
    expect(screen.queryByTestId('neural-result')).not.toBeInTheDocument();
  });

  it('rejects empty, oversized and unsupported files before upload', async () => {
    const spy = installFetch({ [STATUS_URL]: () => json(READY_STATUS) });
    const { container } = await openNeuralView();
    chooseFile(container, new File([], 'empty.png', { type: 'image/png' }));
    expect(await screen.findByText(/empty \(0 bytes\)/)).toBeInTheDocument();
    chooseFile(container, new File([new Uint8Array(1024 * 1024 + 1)], 'big.png', { type: 'image/png' }));
    expect(await screen.findByText(/exceeds the upload limit/)).toBeInTheDocument();
    chooseFile(container, new File(['x'], 'notes.txt', { type: 'text/plain' }));
    expect(await screen.findByText(/Unsupported file type/)).toBeInTheDocument();
    expect(runButton()).toBeDisabled();
    expect(urlsCalled(spy)).not.toContain(PREDICT_URL);
  });

  it('only trusts same-origin case thumbnails and http(s) sources', () => {
    expect(safeThumbnailUrl(`/api/v1/neural-knowledge/cases/${CASE_ID}`)).not.toBeNull();
    for (const bad of ['https://evil.example/x.png', '/api/v1/neural-knowledge/cases/../x', null]) {
      expect(safeThumbnailUrl(bad)).toBeNull();
    }
    expect(safeSourceUrl('data:text/html,x')).toBeNull();
    expect(safeSourceUrl('file:///etc/passwd')).toBeNull();
    expect(validateLeafFile(new File(['x'], 'leaf.TIF', { type: '' }), 10)).toBeNull();
    expect(validateLeafFile(new File(['x'], 'leaf.gif', { type: '' }), 10)).toMatch(/Unsupported file extension/);
  });
});
