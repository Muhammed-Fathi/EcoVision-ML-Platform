import type { ReactNode } from 'react';

export type BadgeTone = 'success' | 'warning' | 'danger' | 'info' | 'neutral' | 'gold';

const TONE_CLASSES: Record<BadgeTone, string> = {
  success: 'bg-success-soft text-success border-primary/35',
  warning: 'bg-warning-soft text-warning border-gold/40',
  danger: 'bg-danger-soft text-danger border-danger/35',
  info: 'bg-primary-soft text-accent border-accent/30',
  neutral: 'bg-elevated text-ink-secondary border-border-strong/70',
  gold: 'bg-gold-soft text-gold border-gold/40',
};

interface StatusBadgeProps {
  tone?: BadgeTone;
  children: ReactNode;
  className?: string;
  /** Allow long descriptive badges (e.g. model names, licenses) to wrap cleanly. */
  wrap?: boolean;
}

export function StatusBadge({
  tone = 'neutral',
  children,
  className = '',
  wrap = false,
}: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium leading-4 tracking-wide ${
        wrap
          ? 'max-w-full flex-wrap whitespace-normal text-left'
          : 'shrink-0 whitespace-nowrap'
      } ${TONE_CLASSES[tone]} ${className}`}
    >
      {children}
    </span>
  );
}
