import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertTriangle,
  BarChart3,
  BookOpen,
  CheckCircle2,
  ChevronRight,
  Database,
  LayoutDashboard,
  Leaf,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Search,
  Sun,
  TreePine,
  WifiOff,
  Wind,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import { BrandLogo } from '../components/BrandLogo';
import { CommandPalette } from '../components/CommandPalette';
import { MethodologyDialog } from '../components/MethodologyDialog';
import { StatusBadge } from '../components/StatusBadge';
import { useTheme } from '../contexts/ThemeContext';
import { WorkspaceContext, type MethodologyTab } from '../contexts/WorkspaceContext';
import { useAsyncData } from '../hooks/useAsyncData';
import { apiClient } from '../services/apiClient';

interface NavItem {
  to: string;
  label: string;
  shortDesc: string;
  icon: typeof LayoutDashboard;
  group: 'Workspace' | 'Intelligence Engines' | 'Analytics & Data';
}

const NAV_ITEMS: NavItem[] = [
  { to: '/', label: 'Dashboard', shortDesc: 'Executive overview', icon: LayoutDashboard, group: 'Workspace' },
  { to: '/air-quality', label: 'Air Quality', shortDesc: 'Historical PM2.5 forecast', icon: Wind, group: 'Intelligence Engines' },
  { to: '/forest-cover', label: 'Forest Cover', shortDesc: 'Terrain classification', icon: TreePine, group: 'Intelligence Engines' },
  { to: '/plant-disease', label: 'Plant Scanner', shortDesc: 'Leaf disease detection', icon: Leaf, group: 'Intelligence Engines' },
  { to: '/performance', label: 'Model Analytics', shortDesc: '15 model families', icon: BarChart3, group: 'Analytics & Data' },
  { to: '/datasets', label: 'Data Explorer', shortDesc: 'Quality, splits & EDA', icon: Database, group: 'Analytics & Data' },
];

const NAV_GROUPS: Array<NavItem['group']> = [
  'Workspace',
  'Intelligence Engines',
  'Analytics & Data',
];

const SIDEBAR_KEY = 'ecovision-sidebar-collapsed';

function readCollapsedInitial(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    return window.localStorage.getItem(SIDEBAR_KEY) === 'true';
  } catch {
    return false;
  }
}

export function AppLayout({ children }: { children: ReactNode }) {
  const location = useLocation();
  const { theme, toggleTheme } = useTheme();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [collapsed, setCollapsed] = useState<boolean>(readCollapsedInitial);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [methodologyOpen, setMethodologyOpen] = useState(false);
  const [methodologyTab, setMethodologyTab] = useState<MethodologyTab>('platform');

  const readiness = useAsyncData((signal) => apiClient.getHealthReady(signal), []);

  const toggleSidebar = useCallback(() => {
    setCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(SIDEBAR_KEY, String(next));
      } catch {
        // Ignore storage errors.
      }
      return next;
    });
  }, []);

  const openMethodology = useCallback((tab: MethodologyTab = 'platform') => {
    setMethodologyTab(tab);
    setMethodologyOpen(true);
  }, []);

  const workspaceValue = useMemo(() => ({ openMethodology }), [openMethodology]);

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    if (!mobileOpen) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMobileOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [mobileOpen]);

  useEffect(() => {
    const onShortcut = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onShortcut);
    return () => window.removeEventListener('keydown', onShortcut);
  }, []);

  const currentNav = NAV_ITEMS.find((item) =>
    item.to === '/' ? location.pathname === '/' : location.pathname.startsWith(item.to),
  );

  const renderReadinessPill = () => {
    if (readiness.loading) {
      return <StatusBadge tone="neutral">Checking API</StatusBadge>;
    }
    if (readiness.error || !readiness.data) {
      return (
        <button
          type="button"
          onClick={readiness.reload}
          className="inline-flex items-center gap-1 rounded-full focus-visible:outline-accent"
          title="Backend unreachable — click to retry"
        >
          <StatusBadge tone="danger">
            <WifiOff className="h-3 w-3" aria-hidden="true" />
            API Offline
          </StatusBadge>
        </button>
      );
    }
    if (readiness.data.data.ready) {
      return (
        <StatusBadge tone="success">
          <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
          3/3 Models Ready
        </StatusBadge>
      );
    }
    const readyCount = Object.values(readiness.data.data.projects).filter((p) => p.ready).length;
    return (
      <StatusBadge tone="warning">
        <AlertTriangle className="h-3 w-3" aria-hidden="true" />
        {readyCount}/3 Ready
      </StatusBadge>
    );
  };

  const renderSidebarBody = (isMobileDrawer: boolean) => {
    const rail = !isMobileDrawer && collapsed;
    return (
      <div className="flex h-full flex-col bg-sidebar text-ink border-r border-borderline">
        {/* Brand header */}
        <div
          className={`flex h-16 shrink-0 items-center border-b border-borderline ${
            rail ? 'justify-center px-2' : 'justify-between px-4'
          }`}
        >
          <NavLink
            to="/"
            className="block min-w-0 focus-visible:outline-accent"
            aria-label="EcoVision dashboard"
          >
            <BrandLogo compact={rail} />
          </NavLink>
          {isMobileDrawer && (
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="rounded-lg p-1.5 text-ink-secondary hover:bg-elevated hover:text-ink"
              aria-label="Close navigation menu"
            >
              <X className="h-5 w-5" aria-hidden="true" />
            </button>
          )}
        </div>

        {/* Grouped navigation */}
        <nav
          aria-label="Primary navigation"
          className={`flex-1 overflow-y-auto py-4 space-y-5 ${rail ? 'px-2' : 'px-3'}`}
        >
          {NAV_GROUPS.map((group) => {
            const groupItems = NAV_ITEMS.filter((item) => item.group === group);
            return (
              <div key={group} className="space-y-1">
                {!rail && (
                  <div className="px-3 pb-1 text-[11px] font-semibold uppercase tracking-[0.1em] text-ink-muted">
                    {group}
                  </div>
                )}
                {groupItems.map(({ to, label, shortDesc, icon: Icon }) => (
                  <NavLink
                    key={to}
                    to={to}
                    end={to === '/'}
                    title={rail ? `${label} — ${shortDesc}` : undefined}
                    aria-label={rail ? label : undefined}
                    className={({ isActive }) =>
                      `relative group flex items-center rounded-xl transition-colors duration-150 ${
                        rail ? 'justify-center p-2.5' : 'gap-3 px-3 py-2.5'
                      } ${
                        isActive
                          ? 'text-accent'
                          : 'text-ink-secondary hover:bg-elevated hover:text-ink'
                      }`
                    }
                  >
                    {({ isActive }) => (
                      <>
                        {isActive && (
                          <motion.span
                            layoutId={isMobileDrawer ? 'eco-nav-mobile-active' : 'eco-nav-desktop-active'}
                            transition={{ type: 'spring', stiffness: 440, damping: 36 }}
                            className="absolute inset-0 rounded-xl border border-primary/30 bg-primary-soft"
                            aria-hidden="true"
                          />
                        )}
                        <Icon
                          className={`relative z-10 h-4 w-4 shrink-0 ${
                            isActive ? 'text-accent' : 'text-ink-muted group-hover:text-ink'
                          }`}
                          aria-hidden="true"
                        />
                        {!rail && (
                          <div className="relative z-10 min-w-0 leading-tight">
                            <div className="text-[13px] font-medium truncate">{label}</div>
                            <div className="text-[11px] text-ink-muted truncate">{shortDesc}</div>
                          </div>
                        )}
                      </>
                    )}
                  </NavLink>
                ))}
              </div>
            );
          })}
        </nav>

        {/* Bottom system readiness & collapse control */}
        <div className={`border-t border-borderline ${rail ? 'p-2 space-y-2' : 'p-3.5 space-y-3'}`}>
          {!rail ? (
            <div className="rounded-xl border border-borderline bg-surface p-3 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
                  System Readiness
                </span>
                <button
                  type="button"
                  onClick={readiness.reload}
                  className="rounded-md p-1 text-ink-muted hover:bg-elevated hover:text-ink"
                  aria-label="Refresh backend readiness status"
                >
                  <RefreshCw
                    className={`h-3.5 w-3.5 ${readiness.loading ? 'animate-spin' : ''}`}
                    aria-hidden="true"
                  />
                </button>
              </div>
              {readiness.data ? (
                <ul className="space-y-1.5 text-[11px]">
                  {(['regression', 'classification', 'images'] as const).map((pid) => {
                    const proj = readiness.data!.data.projects[pid];
                    const name = pid === 'regression' ? 'Air Quality' : pid === 'classification' ? 'Forest Cover' : 'Plant Scanner';
                    return (
                      <li key={pid} className="flex items-center justify-between gap-2">
                        <span className="text-ink-secondary">{name}</span>
                        <span
                          className={`inline-flex items-center gap-1.5 font-medium ${
                            proj.ready ? 'text-success' : 'text-warning'
                          }`}
                        >
                          <span
                            className={`h-1.5 w-1.5 rounded-full ${
                              proj.ready ? 'bg-accent' : 'bg-gold'
                            }`}
                            aria-hidden="true"
                          />
                          {proj.ready ? 'Ready' : proj.status}
                        </span>
                      </li>
                    );
                  })}
                </ul>
              ) : (
                <p className="text-[11px] text-ink-muted">
                  {readiness.loading ? 'Checking backend...' : 'Status unavailable.'}
                </p>
              )}
            </div>
          ) : (
            <button
              type="button"
              onClick={readiness.reload}
              title="Refresh system readiness"
              aria-label="Refresh backend readiness status"
              className="flex w-full items-center justify-center rounded-xl border border-borderline bg-surface p-2.5 text-ink-secondary hover:bg-elevated hover:text-ink"
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  readiness.data?.data.ready ? 'bg-accent' : readiness.error ? 'bg-danger' : 'bg-gold'
                }`}
                aria-hidden="true"
              />
            </button>
          )}

          {!isMobileDrawer && (
            <button
              type="button"
              onClick={toggleSidebar}
              aria-label={rail ? 'Expand sidebar' : 'Collapse sidebar'}
              aria-expanded={!rail}
              className={`flex w-full items-center rounded-xl border border-borderline bg-subtle px-3 py-2 text-xs font-medium text-ink-secondary transition-colors hover:bg-elevated hover:text-ink ${
                rail ? 'justify-center px-0' : 'justify-between'
              }`}
            >
              {!rail && <span>Collapse sidebar</span>}
              {rail ? (
                <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
              ) : (
                <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
          )}
        </div>
      </div>
    );
  };

  return (
    <WorkspaceContext.Provider value={workspaceValue}>
      <div className="min-h-screen flex bg-canvas text-ink">
        <a href="#main-content" className="skip-link">
          Skip to main content
        </a>

        {/* Desktop collapsible sidebar */}
        <aside
          data-testid="desktop-sidebar"
          data-collapsed={collapsed ? 'true' : 'false'}
          className={`hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:block transition-[width] duration-200 ease-out ${
            collapsed ? 'lg:w-[74px]' : 'lg:w-[260px]'
          }`}
        >
          {renderSidebarBody(false)}
        </aside>

        {/* Mobile animated slide-over drawer */}
        <AnimatePresence>
          {mobileOpen && (
            <div
              className="fixed inset-0 z-50 lg:hidden flex"
              role="dialog"
              aria-modal="true"
              aria-label="Mobile navigation"
            >
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.18 }}
                className="fixed inset-0 backdrop-blur-xs"
                style={{ backgroundColor: 'var(--bg-overlay)' }}
                onClick={() => setMobileOpen(false)}
              />
              <motion.div
                initial={{ x: '-100%' }}
                animate={{ x: 0 }}
                exit={{ x: '-100%' }}
                transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
                className="relative z-10 h-full w-[272px] max-w-[85vw] shadow-elevated"
              >
                {renderSidebarBody(true)}
              </motion.div>
            </div>
          )}
        </AnimatePresence>

        {/* Main workspace column */}
        <div
          className={`flex flex-1 flex-col min-w-0 max-w-full transition-[padding-left] duration-200 ease-out ${
            collapsed ? 'lg:pl-[74px]' : 'lg:pl-[260px]'
          }`}
        >
          <header
            className="sticky top-0 z-20 flex h-16 items-center justify-between gap-3 border-b border-borderline px-4 sm:px-6 backdrop-blur-md"
            style={{ backgroundColor: 'var(--bg-header)' }}
          >
            <div className="flex items-center gap-3 min-w-0">
              <button
                type="button"
                onClick={() => setMobileOpen(true)}
                className="inline-flex items-center justify-center rounded-lg border border-borderline bg-surface p-2 text-ink-secondary hover:bg-elevated hover:text-ink lg:hidden"
                aria-label="Open navigation menu"
              >
                <Menu className="h-5 w-5" aria-hidden="true" />
              </button>
              <nav aria-label="Breadcrumb" className="flex items-center gap-1.5 text-sm min-w-0">
                <span className="hidden sm:inline font-medium text-ink-muted">EcoVision</span>
                <ChevronRight
                  className="hidden sm:inline h-3.5 w-3.5 text-ink-muted shrink-0"
                  aria-hidden="true"
                />
                <span className="font-semibold text-ink truncate">
                  {currentNav?.label ?? 'Workspace'}
                </span>
              </nav>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setPaletteOpen(true)}
                className="inline-flex items-center gap-2 rounded-lg border border-borderline bg-surface px-2.5 py-1.5 text-xs text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
                aria-label="Open quick navigation"
              >
                <Search className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span className="hidden md:inline">Quick jump...</span>
                <kbd className="hidden sm:inline rounded border border-borderline bg-elevated px-1.5 py-0.5 font-mono text-[10px] text-ink-muted">
                  Ctrl K
                </kbd>
              </button>

              <button
                type="button"
                onClick={() => openMethodology('platform')}
                className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-borderline bg-surface text-ink-secondary transition-colors hover:border-border-strong hover:text-accent shrink-0"
                aria-label="Open methodology and scientific scope"
                title="Methodology & Scientific Scope"
              >
                <BookOpen className="h-4 w-4 shrink-0" aria-hidden="true" />
              </button>

              <button
                type="button"
                onClick={toggleTheme}
                data-testid="theme-toggle"
                aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
                className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-borderline bg-surface text-ink-secondary transition-colors hover:border-border-strong hover:text-accent shrink-0"
              >
                {theme === 'dark' ? (
                  <Sun className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <Moon className="h-4 w-4" aria-hidden="true" />
                )}
              </button>

              <div className="hidden sm:block">{renderReadinessPill()}</div>
            </div>
          </header>

          <main id="main-content" className="flex-1 min-w-0 scroll-mt-24 px-4 py-6 sm:px-6 lg:px-8 max-w-7xl w-full mx-auto">
            {children}
          </main>

          <footer className="border-t border-borderline bg-surface/50 px-4 py-4 sm:px-6 lg:px-8 text-xs text-ink-muted">
            <div className="max-w-7xl mx-auto flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
              <span>EcoVision — Environmental Intelligence Platform</span>
              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={() => openMethodology('platform')}
                  className="hover:text-accent transition-colors"
                >
                  Methodology &amp; Scope
                </button>
                <span className="font-mono text-[11px] text-ink-muted">API v1</span>
              </div>
            </div>
          </footer>
        </div>

        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          onOpenMethodology={() => openMethodology('platform')}
          onToggleSidebar={toggleSidebar}
        />

        <MethodologyDialog
          open={methodologyOpen}
          initialTab={methodologyTab}
          onClose={() => setMethodologyOpen(false)}
        />
      </div>
    </WorkspaceContext.Provider>
  );
}
