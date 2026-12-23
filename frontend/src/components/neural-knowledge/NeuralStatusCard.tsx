import type { NeuralServiceState, NeuralStatusResponse } from '../../types/neuralKnowledge';
import { StatusBadge, type BadgeTone } from '../StatusBadge';

const STATE_BADGE: Record<NeuralServiceState, { tone: BadgeTone; label: string }> = {
  disabled: { tone: 'neutral', label: 'Disabled' },
  missing: { tone: 'warning', label: 'Not installed' },
  invalid: { tone: 'danger', label: 'Invalid artifacts' },
  limited: { tone: 'warning', label: 'Limited' },
  ready: { tone: 'success', label: 'Ready' },
};

const COMPONENT_LABELS: Array<[keyof NeuralStatusResponse['components'], string]> = [
  ['model', 'Neural model'],
  ['case_index', 'Training-case index'],
  ['policy', 'Decision policy'],
  ['facts', 'Curated facts'],
  ['attribution', 'Grad-CAM'],
];

const COMPONENT_TONE: Record<string, BadgeTone> = {
  ok: 'success',
  missing: 'warning',
  invalid: 'danger',
  not_checked: 'neutral',
};

export function NeuralStatusCard({ status }: { status: NeuralStatusResponse }) {
  const badge = STATE_BADGE[status.state];
  const cannotSupport =
    status.state === 'limited' &&
    (status.components.case_index.status !== 'ok' || status.components.policy.status !== 'ok');

  return (
    <section className="eco-card p-5 space-y-3" aria-label="Neural knowledge service status">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-ink">Neural knowledge service</h2>
        <span data-testid="neural-state">
          <StatusBadge tone={badge.tone}>{badge.label}</StatusBadge>
        </span>
      </div>

      {status.state === 'disabled' ? (
        <p className="text-xs text-ink-secondary leading-relaxed">
          This experimental feature is turned off on this server. An operator can enable it by
          setting <code className="font-mono text-ink">ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true</code>,
          providing verified artifacts, and restarting the backend. The classical A3 model is not
          affected.
        </p>
      ) : (
        <>
          <ul className="divide-y divide-borderline rounded-lg border border-borderline">
            {COMPONENT_LABELS.map(([key, label]) => {
              const component = status.components[key];
              return (
                <li key={key} className="flex flex-col gap-1 px-3 py-2 sm:flex-row sm:items-start sm:gap-3">
                  <div className="flex items-center justify-between gap-2 sm:w-60 sm:shrink-0">
                    <span className="text-xs font-medium text-ink">{label}</span>
                    <StatusBadge tone={COMPONENT_TONE[component.status]}>
                      {component.status.replace('_', ' ')}
                    </StatusBadge>
                  </div>
                  <p className="text-[11px] text-ink-muted leading-relaxed break-words">
                    {component.detail}
                  </p>
                </li>
              );
            })}
          </ul>
          {cannotSupport && (
            <p className="text-[11px] text-warning leading-relaxed">
              Analysis can run, but no result can be reported as supported without a verified case
              index and a reviewed decision policy.
            </p>
          )}
          {!status.can_predict && (
            <p className="text-[11px] text-warning leading-relaxed">
              Analysis is unavailable until the model is installed and verified.
            </p>
          )}
        </>
      )}
    </section>
  );
}
