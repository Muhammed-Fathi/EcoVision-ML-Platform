import { AnimatePresence, motion } from 'framer-motion';
import { BookOpen, Leaf, ShieldCheck, TreePine, Wind, X } from 'lucide-react';
import { useEffect, useState } from 'react';

type MethodologyTab = 'platform' | 'air' | 'forest' | 'plant';

interface MethodologyDialogProps {
  open: boolean;
  initialTab?: MethodologyTab;
  onClose: () => void;
}

const TABS: Array<{ id: MethodologyTab; label: string; icon: typeof BookOpen }> = [
  { id: 'platform', label: 'Platform Scope', icon: ShieldCheck },
  { id: 'air', label: 'Air Quality', icon: Wind },
  { id: 'forest', label: 'Forest Cover', icon: TreePine },
  { id: 'plant', label: 'Plant Disease', icon: Leaf },
];

export function MethodologyDialog({
  open,
  initialTab = 'platform',
  onClose,
}: MethodologyDialogProps) {
  const [tab, setTab] = useState<MethodologyTab>(initialTab);

  useEffect(() => {
    if (open) setTab(initialTab);
  }, [open, initialTab]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          role="dialog"
          aria-modal="true"
          aria-label="Methodology and scientific scope"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.18 }}
          className="fixed inset-0 z-[60] flex items-center justify-center p-4 backdrop-blur-sm"
          style={{ backgroundColor: 'var(--bg-overlay)' }}
          onClick={onClose}
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: 12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: 8 }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
            className="w-full max-w-2xl max-h-[88vh] overflow-hidden rounded-2xl border border-border-strong bg-surface shadow-elevated flex flex-col"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-3 border-b border-borderline bg-elevated px-5 py-4">
              <div className="flex items-center gap-2.5 min-w-0">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-primary/30 bg-primary-soft text-accent">
                  <BookOpen className="h-4 w-4" aria-hidden="true" />
                </div>
                <div className="min-w-0">
                  <h2 className="text-sm font-semibold text-ink truncate">Methodology &amp; Scientific Scope</h2>
                  <p className="text-[11px] text-ink-muted">Evaluation design, limitations &amp; data attribution</p>
                </div>
              </div>
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg p-1.5 text-ink-secondary hover:bg-surface hover:text-ink"
                aria-label="Close methodology dialog"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            <div className="flex flex-wrap gap-1.5 border-b border-borderline bg-subtle px-5 py-2.5">
              {TABS.map(({ id, label, icon: Icon }) => {
                const active = tab === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setTab(id)}
                    className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                      active
                        ? 'bg-primary-soft text-accent border border-primary/35'
                        : 'text-ink-secondary border border-transparent hover:bg-elevated hover:text-ink'
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                    {label}
                  </button>
                );
              })}
            </div>

            <div className="overflow-y-auto p-5 space-y-4 text-sm text-ink-secondary leading-relaxed">
              {tab === 'platform' && (
                <>
                  <p>
                    EcoVision unites three independent supervised machine learning pipelines in a single workspace.
                    All preprocessing was fitted strictly on training partitions using deterministic splits
                    (<span className="font-mono text-xs text-ink">random_state = 42</span> where applicable), with held-out
                    test sets reserved exclusively for final reporting.
                  </p>
                  <ul className="list-disc pl-5 space-y-2 text-xs">
                    <li>
                      <strong className="text-ink">15 Evaluated Model Families:</strong> 6 regression, 6 tabular
                      classification, and 3 image classification models. Reference baselines (persistence and majority
                      class) are always reported separately and never counted as trained model families.
                    </li>
                    <li>
                      <strong className="text-ink">Task Separation:</strong> Regression error metrics (MAE, MSE, RMSE, R²)
                      and classification scores (Accuracy, Balanced Accuracy, Macro/Weighted F1) are never ranked together.
                    </li>
                    <li>
                      <strong className="text-ink">Local History Privacy:</strong> Optional browser prediction history
                      stores only completed numerical/label results locally and never stores uploaded leaf images.
                    </li>
                    <li>
                      <strong className="text-ink">Academic Provenance:</strong> Detailed engineering records, commit
                      provenance, artifact checksums, and dataset licenses are maintained in the repository documentation.
                    </li>
                  </ul>
                </>
              )}

              {tab === 'air' && (
                <>
                  <h3 className="text-xs font-semibold uppercase tracking-wide text-ink">
                    Air Pollution Forecasting (Beijing 2013–2017)
                  </h3>
                  <ul className="list-disc pl-5 space-y-2 text-xs">
                    <li>
                      <strong className="text-ink">Historical Forecasting Only:</strong> Predicts next-hour PM2.5
                      concentration (µg/m³) from historical records across 12 Beijing monitoring sites. It is not a live
                      monitoring or public-health alert system.
                    </li>
                    <li>
                      <strong className="text-ink">Strict 168-Hour Window:</strong> Custom forecasts require exactly 168
                      consecutive preceding hourly observations (Beijing local time, UTC+8) with columns{' '}
                      <span className="font-mono text-ink">timestamp, pm25, pm10</span>. Missing hours are never silently
                      interpolated or fabricated.
                    </li>
                    <li>
                      <strong className="text-ink">Attribution:</strong> Beijing Multi-Site Air-Quality Data (S. Chen,
                      UCI Machine Learning Repository, CC BY 4.0). Chronological split prevents future data leakage.
                    </li>
                  </ul>
                </>
              )}

              {tab === 'forest' && (
                <>
                  <h3 className="text-xs font-semibold uppercase tracking-wide text-ink">
                    Forest Cover Classification (UCI Covertype)
                  </h3>
                  <ul className="list-disc pl-5 space-y-2 text-xs">
                    <li>
                      <strong className="text-ink">Feature Encoding:</strong> Ten continuous terrain, hydrology, road,
                      solar hillshade, and fire-point measurements plus wilderness area (4 choices) and soil type
                      (40 choices) are expanded server-side into 54 encoded features.
                    </li>
                    <li>
                      <strong className="text-ink">Uncalibrated Probabilities:</strong> Displayed per-class probabilities
                      reflect raw <span className="font-mono text-ink">predict_proba()</span> scores rather than calibrated
                      certainty.
                    </li>
                    <li>
                      <strong className="text-ink">Generalization Note:</strong> Evaluated using a stratified group split
                      across 30×30 m cells without a spatial block generalization claim across unseen forest regions.
                    </li>
                    <li>
                      <strong className="text-ink">Attribution:</strong> UCI Covertype Dataset (CC BY 4.0).
                    </li>
                  </ul>
                </>
              )}

              {tab === 'plant' && (
                <>
                  <h3 className="text-xs font-semibold uppercase tracking-wide text-ink">
                    Plant Disease Image Classification (PlantVillage)
                  </h3>
                  <ul className="list-disc pl-5 space-y-2 text-xs">
                    <li>
                      <strong className="text-ink">Laboratory Imagery Scope:</strong> Trained and evaluated on controlled
                      laboratory leaf images from PlantVillage (38 plant/disease classes across 14 crop species) using RGB
                      64×64 classical color, edge, and texture features. It is not validated on field photography and does
                      not provide agronomic diagnosis or treatment advice.
                    </li>
                    <li>
                      <strong className="text-ink">Uncalibrated Model Confidence:</strong> Confidence scores are raw
                      Random Forest vote fractions across 38 classes — not calibrated disease probabilities. When a model
                      exposes no probabilities, confidence is reported honestly as unavailable.
                    </li>
                    <li>
                      <strong className="text-ink">CP02 Validation Selective-Prediction Audit (Experimental, Off by Default):</strong>{' '}
                      Baseline validation accuracy is <span className="font-mono text-ink">80.92%</span> (3,430/4,239).
                      At candidate global threshold <span className="font-mono text-ink">0.20</span>, accepted-subset
                      validation accuracy is <span className="font-mono text-ink">91.78%</span> (2,903/3,163; 260 accepted
                      incorrect) with <span className="font-mono text-ink">74.62%</span> coverage and{' '}
                      <span className="font-mono text-ink">25.38%</span> abstention (1,076/4,239).{' '}
                      <strong className="text-ink">91.78% is NOT universal disease classification accuracy.</strong>
                    </li>
                    <li>
                      <strong className="text-ink">Per-Class &amp; Sample-Size Limitations (t = 0.20):</strong> True-class:
                      17/38 classes ≥90%, 21/38 &lt;90%, 12/38 &lt;50% coverage, 14/38 small sample (e.g., Apple scab 0/8,
                      Cedar apple rust 0/2, Potato healthy 0/1, Raspberry healthy 2/7, Tomato early blight 5/16, Corn gray
                      leaf spot 6/19, Potato late blight 2/6). Predicted-class precision: 3/38 zero accepted, 5/38 &lt;90%
                      (Corn NLB 82.81%, Soybean healthy 84.63%, Apple healthy 85.86%, Tomato spider mites 86.32%, Tomato
                      TYLCV 88.60%), and 12/30 ≥90% precision classes have fewer than 30 accepted predictions.
                    </li>
                    <li>
                      <strong className="text-ink">Methodological Disclosures:</strong> Validation partition reuse during
                      model selection; previously exposed test partition (11,532 images); inferred (unverified) leaf
                      groups; no validated out-of-distribution (OOD) or unsupported-species detection. Production policy
                      activation is not authorized.
                    </li>
                    <li>
                      <strong className="text-ink">Honest Benchmark Behavior:</strong> All documented benchmark predictions
                      are preserved as produced by the accepted model, including real misclassifications.
                    </li>
                    <li>
                      <strong className="text-ink">Attribution:</strong> PlantVillage Dataset (Mohanty et al.; consult
                      repository attribution metadata for licensing terms). Raw dataset images are not redistributed.
                    </li>
                  </ul>
                </>
              )}
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
