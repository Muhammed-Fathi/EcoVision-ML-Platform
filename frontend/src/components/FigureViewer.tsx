import { AnimatePresence, motion } from 'framer-motion';
import { Download, Maximize2, X } from 'lucide-react';
import { useEffect, useState } from 'react';
import type { FigureAsset } from '../types/api';
import { formatBytes, humanizeFigureName } from '../utils/formatters';
import { EmptyState } from './StatePanels';

interface FigureViewerProps {
  figures: FigureAsset[];
  emptyMessage?: string;
}

export function FigureViewer({
  figures,
  emptyMessage = 'No evaluation figures are available for this selection.',
}: FigureViewerProps) {
  const [selected, setSelected] = useState<FigureAsset | null>(null);

  useEffect(() => {
    if (!selected) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setSelected(null);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selected]);

  if (figures.length === 0) {
    return <EmptyState title="No Figures Available" description={emptyMessage} />;
  }

  return (
    <>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {figures.map((fig) => {
          const title = humanizeFigureName(fig.filename);
          return (
            <figure
              key={fig.asset_id}
              className="eco-card-hover overflow-hidden flex flex-col group"
            >
              <button
                type="button"
                onClick={() => setSelected(fig)}
                className="relative block aspect-[16/10] w-full overflow-hidden bg-white border-b border-borderline text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent"
                aria-label={`Enlarge figure: ${title}`}
              >
                <img
                  src={fig.url}
                  alt={title}
                  loading="lazy"
                  className="h-full w-full object-contain p-2 transition-transform duration-300 group-hover:scale-[1.03]"
                />
                <span className="absolute right-2.5 top-2.5 rounded-lg border border-slate-300/80 bg-white/95 p-1.5 text-slate-700 shadow-sm transition-opacity opacity-80 group-hover:opacity-100">
                  <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
                </span>
              </button>
              <figcaption className="flex items-center justify-between gap-2 px-4 py-3 bg-surface">
                <span className="text-xs font-medium text-ink truncate">{title}</span>
                <span className="text-[11px] text-ink-muted tabular-nums shrink-0">
                  {formatBytes(fig.size_bytes)}
                </span>
              </figcaption>
            </figure>
          );
        })}
      </div>

      <AnimatePresence>
        {selected && (
          <motion.div
            role="dialog"
            aria-modal="true"
            aria-label={humanizeFigureName(selected.filename)}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
            className="fixed inset-0 z-[60] flex items-center justify-center p-4 backdrop-blur-sm"
            style={{ backgroundColor: 'var(--bg-overlay)' }}
            onClick={() => setSelected(null)}
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.96, y: 10 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.97, y: 8 }}
              transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
              className="relative max-h-[92vh] w-full max-w-5xl overflow-hidden rounded-2xl border border-border-strong bg-surface shadow-elevated flex flex-col"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-center justify-between gap-3 border-b border-borderline px-5 py-3.5 bg-elevated">
                <div className="min-w-0">
                  <h3 className="text-sm font-semibold text-ink truncate">
                    {humanizeFigureName(selected.filename)}
                  </h3>
                  <p className="text-[11px] text-ink-muted tabular-nums">
                    {formatBytes(selected.size_bytes)} · PNG evaluation figure
                  </p>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <a
                    href={selected.url}
                    download={selected.filename}
                    className="eco-btn-secondary py-1.5 px-3 text-xs"
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    Download
                  </a>
                  <button
                    type="button"
                    onClick={() => setSelected(null)}
                    className="rounded-lg p-1.5 text-ink-secondary hover:bg-surface hover:text-ink"
                    aria-label="Close figure preview"
                  >
                    <X className="h-5 w-5" aria-hidden="true" />
                  </button>
                </div>
              </div>
              <div className="flex-1 overflow-auto bg-white p-4 flex items-center justify-center">
                <img
                  src={selected.url}
                  alt={humanizeFigureName(selected.filename)}
                  className="max-h-[78vh] w-auto max-w-full rounded object-contain"
                />
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}
