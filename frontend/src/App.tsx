import { MotionConfig } from 'framer-motion';
import { lazy, Suspense } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { ErrorBoundary } from './components/ErrorBoundary';
import { ScrollManager } from './components/ScrollManager';
import { LoadingState } from './components/StatePanels';
import { ThemeProvider } from './contexts/ThemeContext';
import { ToastProvider } from './contexts/ToastContext';
import { AppLayout } from './layouts/AppLayout';

const DashboardPage = lazy(() =>
  import('./pages/DashboardPage').then((mod) => ({ default: mod.DashboardPage })),
);
const AirQualityPage = lazy(() =>
  import('./pages/AirQualityPage').then((mod) => ({ default: mod.AirQualityPage })),
);
const ForestCoverPage = lazy(() =>
  import('./pages/ForestCoverPage').then((mod) => ({ default: mod.ForestCoverPage })),
);
const PlantDiseasePage = lazy(() =>
  import('./pages/PlantDiseasePage').then((mod) => ({ default: mod.PlantDiseasePage })),
);
const PerformancePage = lazy(() =>
  import('./pages/PerformancePage').then((mod) => ({ default: mod.PerformancePage })),
);
const DatasetsPage = lazy(() =>
  import('./pages/DatasetsPage').then((mod) => ({ default: mod.DatasetsPage })),
);

export function AppRoutes() {
  return (
    <ThemeProvider>
      <MotionConfig reducedMotion="user">
        <ToastProvider>
          <ScrollManager />
          <AppLayout>
            <Suspense fallback={<LoadingState message="Loading EcoVision workspace..." />}>
              <Routes>
                <Route path="/" element={<DashboardPage />} />
                <Route path="/air-quality" element={<AirQualityPage />} />
                <Route path="/forest-cover" element={<ForestCoverPage />} />
                <Route path="/plant-disease" element={<PlantDiseasePage />} />
                <Route path="/performance" element={<PerformancePage />} />
                <Route path="/datasets" element={<DatasetsPage />} />
                <Route path="*" element={<Navigate to="/" replace />} />
              </Routes>
            </Suspense>
          </AppLayout>
        </ToastProvider>
      </MotionConfig>
    </ThemeProvider>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </ErrorBoundary>
  );
}
