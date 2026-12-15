import type { ReactNode } from 'react';

interface MetricCardProps {
  label: string;
  value: ReactNode;
  subtitle?: string;
  icon?: ReactNode;
  accent?: 'primary' | 'gold' | 'neutral' | 'warning' | 'forest' | 'teal' | 'slate' | 'amber';
}

const ICON_TONE: Record<NonNullable<MetricCardProps['accent']>, string> = {
  primary: 'bg-primary-soft text-accent border-primary/30',
  forest: 'bg-primary-soft text-accent border-primary/30',
  teal: 'bg-primary-soft text-accent border-primary/30',
  gold: 'bg-gold-soft text-gold border-gold/35',
  neutral: 'bg-elevated text-ink-secondary border-borderline',
  slate: 'bg-elevated text-ink-secondary border-borderline',
  warning: 'bg-warning-soft text-warning border-gold/35',
  amber: 'bg-warning-soft text-warning border-gold/35',
};

export function MetricCard({
  label,
  value,
  subtitle,
  icon,
  accent = 'primary',
}: MetricCardProps) {
  return (
    <div className="eco-card-hover p-5 flex flex-col justify-between gap-3">
      <div className="flex items-start justify-between gap-3">
        <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-ink-muted">
          {label}
        </span>
        {icon && (
          <div
            className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border ${ICON_TONE[accent]}`}
            aria-hidden="true"
          >
            {icon}
          </div>
        )}
      </div>
      <div className="min-w-0">
        <div className="text-2xl sm:text-[28px] font-semibold tracking-tight text-ink tabular-nums leading-none">
          {value}
        </div>
        {subtitle && (
          <p className="mt-2 text-xs text-ink-secondary leading-snug">{subtitle}</p>
        )}
      </div>
    </div>
  );
}
