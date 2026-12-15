import { useEffect, useRef } from 'react';
import { useLocation, useNavigationType } from 'react-router-dom';

/**
 * Ensures new route navigations open cleanly at the top so headings are never
 * tucked behind the sticky header, while honoring in-page hash anchors (offset
 * via CSS scroll-padding-top) and browser back/forward (POP) scroll restoration.
 */
export function ScrollManager() {
  const { pathname, hash } = useLocation();
  const navigationType = useNavigationType();
  const prevPathRef = useRef(pathname);

  useEffect(() => {
    if (hash) {
      const targetId = decodeURIComponent(hash.slice(1));
      const el = document.getElementById(targetId);
      if (el) {
        el.scrollIntoView({ behavior: 'auto', block: 'start' });
        prevPathRef.current = pathname;
        return;
      }
    }

    if (prevPathRef.current !== pathname && navigationType !== 'POP') {
      window.scrollTo({ top: 0, left: 0, behavior: 'auto' });
    }
    prevPathRef.current = pathname;
  }, [pathname, hash, navigationType]);

  return null;
}
