import { AnimatePresence, motion } from 'framer-motion';
import {
  BarChart3,
  BookOpen,
  Database,
  LayoutDashboard,
  Leaf,
  Moon,
  PanelLeft,
  Search,
  Sun,
  TreePine,
  Wind,
} from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useTheme } from '../contexts/ThemeContext';

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  onOpenMethodology: () => void;
  onToggleSidebar: () => void;
}

interface PaletteItem {
  id: string;
  group: string;
  label: string;
  subtitle: string;
  icon: typeof Search;
  action: () => void;
}

export function CommandPalette({
  open,
  onClose,
  onOpenMethodology,
  onToggleSidebar,
}: CommandPaletteProps) {
  const navigate = useNavigate();
  const { theme, toggleTheme } = useTheme();
  const [query, setQuery] = useState('');
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const items = useMemo<PaletteItem[]>(() => {
    const go = (path: string) => () => {
      navigate(path);
      onClose();
    };
    return [
      { id: 'nav-dashboard', group: 'Workspace', label: 'Executive Dashboard', subtitle: 'Overview, KPIs & dataset charts', icon: LayoutDashboard, action: go('/') },
      { id: 'nav-air', group: 'Intelligence Engines', label: 'Air Quality Intelligence', subtitle: 'Historical PM2.5 t+1h forecast', icon: Wind, action: go('/air-quality') },
      { id: 'nav-forest', group: 'Intelligence Engines', label: 'Forest Intelligence', subtitle: '7-class terrain & soil classification', icon: TreePine, action: go('/forest-cover') },
      { id: 'nav-plant', group: 'Intelligence Engines', label: 'AI Plant Scanner', subtitle: '38-class leaf disease classification', icon: Leaf, action: go('/plant-disease') },
      { id: 'nav-perf', group: 'Analytics & Data', label: 'Model Analytics', subtitle: 'Compare 15 evaluated model families', icon: BarChart3, action: go('/performance') },
      { id: 'nav-data', group: 'Analytics & Data', label: 'Data Explorer', subtitle: 'Quality summaries, splits & EDA gallery', icon: Database, action: go('/datasets') },
      {
        id: 'act-theme',
        group: 'Preferences',
        label: `Switch to ${theme === 'dark' ? 'Light' : 'Dark'} Theme`,
        subtitle: 'Persist interface color theme locally',
        icon: theme === 'dark' ? Sun : Moon,
        action: () => {
          toggleTheme();
          onClose();
        },
      },
      {
        id: 'act-sidebar',
        group: 'Preferences',
        label: 'Toggle Sidebar Width',
        subtitle: 'Switch between expanded and icon-only rail',
        icon: PanelLeft,
        action: () => {
          onToggleSidebar();
          onClose();
        },
      },
      {
        id: 'act-method',
        group: 'Reference',
        label: 'Open Methodology & Scope',
        subtitle: 'Scientific notes, limitations & attribution',
        icon: BookOpen,
        action: () => {
          onClose();
          onOpenMethodology();
        },
      },
    ];
  }, [navigate, onClose, onOpenMethodology, onToggleSidebar, theme, toggleTheme]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (item) =>
        item.label.toLowerCase().includes(q) ||
        item.subtitle.toLowerCase().includes(q) ||
        item.group.toLowerCase().includes(q),
    );
  }, [items, query]);

  useEffect(() => {
    if (open) {
      setQuery('');
      setActiveIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        setActiveIdx((prev) => (filtered.length ? (prev + 1) % filtered.length : 0));
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        setActiveIdx((prev) => (filtered.length ? (prev - 1 + filtered.length) % filtered.length : 0));
      } else if (e.key === 'Enter' && filtered[activeIdx]) {
        e.preventDefault();
        filtered[activeIdx].action();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, filtered, activeIdx, onClose]);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          role="dialog"
          aria-modal="true"
          aria-label="Quick navigation"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.16 }}
          className="fixed inset-0 z-[60] flex items-start justify-center p-4 pt-[12vh] backdrop-blur-sm"
          style={{ backgroundColor: 'var(--bg-overlay)' }}
          onClick={onClose}
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.97, y: -8 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: -6 }}
            transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
            className="w-full max-w-lg overflow-hidden rounded-2xl border border-border-strong bg-surface shadow-elevated"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-2.5 border-b border-borderline px-4 py-3">
              <Search className="h-4 w-4 text-ink-muted shrink-0" aria-hidden="true" />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Jump to a workspace, model, or action..."
                className="w-full bg-transparent text-sm text-ink placeholder:text-ink-muted focus:outline-none"
                aria-label="Search navigation and actions"
              />
              <kbd className="rounded border border-borderline bg-elevated px-1.5 py-0.5 font-mono text-[10px] text-ink-muted">
                ESC
              </kbd>
            </div>
            <div className="max-h-80 overflow-y-auto p-2">
              {filtered.length === 0 ? (
                <div className="px-3 py-8 text-center text-xs text-ink-muted">
                  No matching destinations or actions.
                </div>
              ) : (
                filtered.map((item, idx) => {
                  const Icon = item.icon;
                  const active = idx === activeIdx;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onMouseEnter={() => setActiveIdx(idx)}
                      onClick={item.action}
                      className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-colors ${
                        active ? 'bg-primary-soft text-accent' : 'text-ink hover:bg-elevated'
                      }`}
                    >
                      <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                      <div className="min-w-0 flex-1">
                        <div className="text-sm font-medium truncate">{item.label}</div>
                        <div className="text-[11px] text-ink-muted truncate">{item.subtitle}</div>
                      </div>
                      <span className="text-[10px] uppercase tracking-wider text-ink-muted shrink-0">
                        {item.group}
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
