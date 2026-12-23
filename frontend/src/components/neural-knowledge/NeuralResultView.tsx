import { ImageOff, ShieldAlert } from 'lucide-react';
import { useState } from 'react';
import type {
  NeuralKnowledge,
  NeuralPredictResponse,
  NeuralSimilarCase,
} from '../../types/neuralKnowledge';
import { formatPercent } from '../../utils/formatters';
import {
  describeClass,
  isSupported,
  safeSourceUrl,
  safeThumbnailUrl,
  scoreTypeLabel,
} from '../../utils/neuralKnowledge';
import { StatusBadge } from '../StatusBadge';

function SectionTitle({ title, note }: { title: string; note?: string }) {
  return (
    <div>
      <h3 className="text-xs font-semibold uppercase tracking-wide text-ink-secondary">{title}</h3>
      {note && <p className="text-[11px] text-ink-muted leading-relaxed">{note}</p>}
    </div>
  );
}

function CaseThumbnail({ item, label }: { item: NeuralSimilarCase; label: string }) {
  const [failed, setFailed] = useState(false);
  const url = safeThumbnailUrl(item.thumbnail_url);
  if (!url || failed) {
    return (
      <span
        className="flex h-12 w-12 shrink-0 items-center justify-center rounded-md border border-borderline bg-elevated text-ink-muted"
        title="Thumbnail not available"
      >
        <ImageOff className="h-4 w-4" aria-hidden="true" />
      </span>
    );
  }
  return (
    <img
      src={url}
      alt={`Training case: ${label}`}
      loading="lazy"
      onError={() => setFailed(true)}
      className="h-12 w-12 shrink-0 rounded-md border border-borderline object-cover"
    />
  );
}

function SimilarCases({ cases }: { cases: NeuralSimilarCase[] }) {
  return (
    <section className="space-y-2" aria-label="Nearest training cases">
      <SectionTitle
        title="Nearest training cases"
        note="Similarity in the learned feature space. Not lesion detection."
      />
      <ul className="space-y-1.5">
        {cases.map((item) => {
          const { plant, condition } = describeClass(item.class_name);
          const label = `${plant} · ${condition}`;
          return (
            <li
              key={item.case_id}
              className="flex items-center gap-3 rounded-lg border border-borderline bg-subtle p-2"
            >
              <CaseThumbnail item={item} label={label} />
              <span className="min-w-0 flex-1 text-xs text-ink break-words">{label}</span>
              <span className="shrink-0 font-mono text-[11px] tabular-nums text-ink-secondary">
                cos {item.cosine_similarity.toFixed(3)}
              </span>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function CuratedFacts({ knowledge }: { knowledge: NeuralKnowledge }) {
  const description = knowledge.description ?? knowledge.short_description;
  const signs = knowledge.typical_visual_signs ?? [];
  const sources = knowledge.sources ?? [];
  const limitations = knowledge.limitations ?? [];
  return (
    <section className="space-y-2 border-t border-borderline pt-3" aria-label="Curated reference facts">
      <SectionTitle
        title="Curated reference facts"
        note="General reference for this class. None of this was observed in your image."
      />
      {description && <p className="text-xs text-ink-secondary leading-relaxed">{description}</p>}
      {signs.length > 0 && (
        <div>
          <p className="text-[11px] font-medium text-ink">Typical signs (not detected in your photo)</p>
          <ul className="list-disc pl-4 text-[11px] text-ink-secondary space-y-0.5">
            {signs.map((sign, index) => (
              <li key={`${index}-${sign}`}>{sign}</li>
            ))}
          </ul>
        </div>
      )}
      {sources.length > 0 && (
        <div>
          <p className="text-[11px] font-medium text-ink">Sources</p>
          <ul className="space-y-0.5 text-[11px] text-ink-muted">
            {sources.map((source, index) => {
              const url = safeSourceUrl(source.url);
              const name = source.title ?? source.publisher ?? url ?? 'Source';
              return (
                <li key={`${name}-${index}`} className="break-words">
                  {url ? (
                    <a href={url} target="_blank" rel="noopener noreferrer" className="text-accent hover:underline">
                      {name}
                    </a>
                  ) : (
                    <span>{name}</span>
                  )}
                  {source.publisher && source.publisher !== name ? ` — ${source.publisher}` : ''}
                </li>
              );
            })}
          </ul>
        </div>
      )}
      {limitations.length > 0 && (
        <ul className="list-disc pl-4 text-[11px] text-ink-muted space-y-0.5">
          {limitations.map((item, index) => (
            <li key={`${index}-${item}`}>{item}</li>
          ))}
        </ul>
      )}
    </section>
  );
}

function Attribution({ explanation }: { explanation: NeuralPredictResponse['explanation'] }) {
  return (
    <section className="space-y-2 border-t border-borderline pt-3" aria-label="Grad-CAM attribution">
      <SectionTitle
        title="Grad-CAM attribution"
        note="Where the model's score was sensitive. Not causal and not a symptom map."
      />
      {explanation.status === 'ok' && explanation.overlay_png_base64 ? (
        <figure className="space-y-1">
          <img
            src={`data:image/png;base64,${explanation.overlay_png_base64}`}
            alt="Grad-CAM attribution overlay for the predicted class"
            className="mx-auto w-full max-w-[224px] rounded-lg border border-border-strong"
          />
          <figcaption className="text-center text-[11px] text-ink-muted">
            Aligned to the model's input view, which may differ from your photo's framing.
          </figcaption>
        </figure>
      ) : (
        <p className="text-[11px] text-warning">
          Attribution unavailable{explanation.reason ? `: ${explanation.reason}` : '.'}
        </p>
      )}
    </section>
  );
}

function SupportedSummary({
  result,
}: {
  result: NeuralPredictResponse & { prediction: NonNullable<NeuralPredictResponse['prediction']> };
}) {
  const derived = describeClass(result.prediction.class_name);
  const knowledge = result.knowledge;
  const healthy = knowledge?.is_healthy ?? knowledge?.healthy ?? knowledge?.healthy_indicator;
  return (
    <>
      <div className="rounded-xl border border-primary/35 bg-primary-soft p-4 space-y-2 text-center">
        <div className="text-[10.5px] font-semibold uppercase tracking-widest text-accent">
          Supported by training-case evidence
        </div>
        <div className="text-xl font-semibold text-ink">{knowledge?.plant ?? derived.plant}</div>
        <div className="text-sm font-medium text-ink">{knowledge?.condition ?? derived.condition}</div>
        {typeof healthy === 'boolean' && (
          <div className="flex justify-center">
            <StatusBadge tone={healthy ? 'success' : 'danger'}>{healthy ? 'Healthy' : 'Diseased'}</StatusBadge>
          </div>
        )}
        <p className="text-[11px] text-ink-secondary">
          Experimental agreement of evidence rules. Not a guarantee or a field diagnosis.
        </p>
      </div>
      <div className="rounded-xl border border-borderline bg-subtle p-3 space-y-1">
        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="font-medium text-ink-secondary">
            {scoreTypeLabel(result.prediction.score_type)}
          </span>
          <span data-testid="neural-score" className="font-semibold tabular-nums text-ink">
            {formatPercent(result.prediction.score, 2)}
          </span>
        </div>
        <p className="text-[11px] text-ink-muted">A model score, not a probability of disease.</p>
      </div>
    </>
  );
}

function WithheldSummary({ decision }: { decision: NeuralPredictResponse['decision'] }) {
  return (
    <div
      data-testid="neural-withheld-panel"
      className="rounded-xl border border-gold/45 bg-warning-soft p-5 space-y-2 text-center"
    >
      <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-full border border-gold/40 bg-surface/70 text-warning">
        <ShieldAlert className="h-5 w-5" aria-hidden="true" />
      </div>
      <div className="text-[10.5px] font-semibold uppercase tracking-widest text-warning">Result withheld</div>
      <div className="text-lg font-semibold text-ink">
        {decision === 'uncertain' ? 'Uncertain' : 'No supported result available'}
      </div>
      <p className="text-xs text-ink-secondary leading-relaxed">
        No diagnosis is issued. Class identity, similar cases, reference facts and attribution are not
        shown.
      </p>
      <div className="flex justify-center">
        <StatusBadge tone="warning">No Definitive Diagnosis</StatusBadge>
      </div>
    </div>
  );
}

export function NeuralResultView({ result }: { result: NeuralPredictResponse }) {
  const supported = isSupported(result);
  return (
    <div className="space-y-4" data-testid="neural-result">
      {supported ? <SupportedSummary result={result} /> : <WithheldSummary decision={result.decision} />}

      {supported && result.similar_cases.length > 0 && <SimilarCases cases={result.similar_cases} />}
      {supported && result.knowledge && <CuratedFacts knowledge={result.knowledge} />}
      {supported && <Attribution explanation={result.explanation} />}

      <section className="space-y-1.5 border-t border-borderline pt-3" aria-label="Decision reasoning">
        <SectionTitle title="Why this result" />
        <ul className="list-disc pl-4 text-[11px] text-ink-secondary space-y-0.5">
          {result.reasoning.reasons.map((reason, index) => (
            <li key={`${index}-${reason}`}>{reason}</li>
          ))}
        </ul>
        {result.reasoning.applied_rules.length > 0 && (
          <p className="text-[11px] text-ink-muted break-words">
            Applied rules:{' '}
            <span className="font-mono">{result.reasoning.applied_rules.join(', ')}</span>
          </p>
        )}
      </section>

      <section className="space-y-1.5 border-t border-borderline pt-3" aria-label="Limitations">
        <SectionTitle title="Limitations" />
        <ul className="list-disc pl-4 text-[11px] text-ink-muted space-y-0.5">
          {result.limitations.map((item, index) => (
            <li key={`${index}-${item}`}>{item}</li>
          ))}
        </ul>
      </section>

      <p className="text-[10px] font-mono text-ink-muted break-all">
        Model SHA-256 {result.model_sha256}
      </p>
    </div>
  );
}
