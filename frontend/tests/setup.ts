import '@testing-library/jest-dom/vitest';

// Minimal jsdom polyfills for Recharts ResponsiveContainer & object URLs in unit tests.
class ResizeObserverMock {
  observe() {}
  unobserve() {}
  disconnect() {}
}

if (typeof window !== 'undefined' && !('ResizeObserver' in window)) {
  Object.defineProperty(window, 'ResizeObserver', {
    writable: true,
    value: ResizeObserverMock,
  });
}

if (typeof URL !== 'undefined' && !URL.createObjectURL) {
  URL.createObjectURL = () => 'blob:mock-preview-url';
}

if (typeof URL !== 'undefined' && !URL.revokeObjectURL) {
  URL.revokeObjectURL = () => {};
}

if (typeof window !== 'undefined') {
  window.scrollTo = () => {};
}
