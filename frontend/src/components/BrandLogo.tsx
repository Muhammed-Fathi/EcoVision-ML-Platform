interface BrandLogoProps {
  compact?: boolean;
  tone?: 'light' | 'dark';
}

export function BrandLogo({ compact = false }: BrandLogoProps) {
  return (
    <div className="inline-flex items-center gap-3 min-w-0">
      <div className="relative flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-border-strong bg-elevated shadow-card">
        <svg viewBox="0 0 36 36" fill="none" className="h-6 w-6" aria-hidden="true">
          <path
            d="M8.5 26.5C8.5 16 15.5 9.5 27 8.5C26 19.5 19.2 26.5 8.5 26.5Z"
            fill="currentColor"
            className="text-primary/35"
          />
          <path
            d="M8.5 26.5C8.5 16 15.5 9.5 27 8.5C26 19.5 19.2 26.5 8.5 26.5Z"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinejoin="round"
            className="text-accent"
          />
          <path
            d="M9.5 25.5C14.2 20.8 18.8 16.5 25 10.5"
            stroke="currentColor"
            strokeWidth="1.75"
            strokeLinecap="round"
            className="text-accent"
          />
          <circle cx="24.5" cy="24.5" r="2.6" fill="currentColor" className="text-gold" />
        </svg>
      </div>
      {!compact && (
        <div className="min-w-0 leading-tight">
          <div className="text-[15px] font-semibold tracking-tight text-ink truncate">EcoVision</div>
          <div className="text-[10.5px] font-medium tracking-wide text-ink-muted truncate">
            Environmental Intelligence Platform
          </div>
        </div>
      )}
    </div>
  );
}
