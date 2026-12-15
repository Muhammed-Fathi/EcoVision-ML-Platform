import { Download, FileJson } from 'lucide-react';
import { useToast } from '../contexts/ToastContext';
import { exportPredictionCsv, exportPredictionJson } from '../utils/predictionHistory';

interface ExportResultBarProps {
  filenameBase: string;
  data: Record<string, unknown>;
}

export function ExportResultBar({ filenameBase, data }: ExportResultBarProps) {
  const { pushToast } = useToast();

  return (
    <div className="flex flex-wrap items-center justify-between gap-2 pt-3 border-t border-borderline">
      <span className="text-[11px] font-medium text-ink-muted whitespace-nowrap">
        Export result
      </span>
      <div className="flex items-center gap-2 shrink-0">
        <button
          type="button"
          onClick={() => {
            exportPredictionJson(filenameBase, data);
            pushToast('Exported prediction as JSON', 'success');
          }}
          className="eco-btn-ghost h-8 px-2.5 py-0 text-xs border border-borderline bg-subtle"
        >
          <FileJson className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          JSON
        </button>
        <button
          type="button"
          onClick={() => {
            exportPredictionCsv(filenameBase, data);
            pushToast('Exported prediction as CSV', 'success');
          }}
          className="eco-btn-ghost h-8 px-2.5 py-0 text-xs border border-borderline bg-subtle"
        >
          <Download className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          CSV
        </button>
      </div>
    </div>
  );
}
