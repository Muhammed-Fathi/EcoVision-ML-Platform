export type AnalysisEngine = 'classical' | 'neural';

interface EngineSwitchProps {
  value: AnalysisEngine;
  onChange: (engine: AnalysisEngine) => void;
}

/** Keeps the accepted classical A3 flow and the experimental neural flow visibly apart. */
export function EngineSwitch({ value, onChange }: EngineSwitchProps) {
  const buttonClass = (active: boolean) =>
    active ? 'eco-btn-primary py-2 px-3.5 text-xs' : 'eco-btn-ghost py-2 px-3.5 text-xs';

  return (
    <div
      role="group"
      aria-label="Analysis engine"
      className="flex w-fit max-w-full flex-wrap gap-1 rounded-xl border border-borderline bg-surface p-1"
    >
      <button
        type="button"
        aria-pressed={value === 'classical'}
        onClick={() => onChange('classical')}
        className={buttonClass(value === 'classical')}
      >
        Classical model (A3)
      </button>
      <button
        type="button"
        aria-pressed={value === 'neural'}
        onClick={() => onChange('neural')}
        className={buttonClass(value === 'neural')}
      >
        Neural knowledge · Experimental
      </button>
    </div>
  );
}
