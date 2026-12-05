import { useEffect, useState } from 'react';

type Theme = 'dark' | 'light';
const KEY = 'sulcus.theme';

/** Dark ("reading room") is the default; light is opt-in and remembered. */
export function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem(KEY) === 'light' ? 'light' : 'dark'));
  useEffect(() => {
    if (theme === 'light') {
      document.documentElement.setAttribute('data-theme', 'light');
      localStorage.setItem(KEY, 'light');
    } else {
      document.documentElement.removeAttribute('data-theme');
      localStorage.removeItem(KEY);
    }
  }, [theme]);
  const next: Theme = theme === 'dark' ? 'light' : 'dark';
  return (
    <button
      type="button"
      className="btn btn--ghost btn--small"
      onClick={() => setTheme(next)}
      aria-label={`Colour theme: ${theme}. Switch to ${next}.`}
      title={`Switch to ${next} theme`}
    >
      {theme === 'dark' ? (
        <svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16">
          <path d="M13.5 9.6A5.8 5.8 0 0 1 6.4 2.5a5.8 5.8 0 1 0 7.1 7.1z" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
        </svg>
      ) : (
        <svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16">
          <circle cx="8" cy="8" r="3" fill="none" stroke="currentColor" strokeWidth="1.4" />
          <path d="M8 1v2M8 13v2M1 8h2M13 8h2M3 3l1.4 1.4M11.6 11.6 13 13M3 13l1.4-1.4M11.6 4.4 13 3" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
        </svg>
      )}
    </button>
  );
}
