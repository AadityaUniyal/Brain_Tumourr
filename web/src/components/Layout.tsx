import { Suspense, useEffect, useRef } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router';
import { useAuth } from '../auth/AuthContext';
import { isMock } from '../lib/format';
import { model3d, useMeta } from '../lib/MetaContext';
import { Logo } from './Logo';
import { MockPanel } from './MockPanel';
import { SignInDialog } from './SignInDialog';
import { Loading } from './Status';
import { ThemeToggle } from './ThemeToggle';

function AuthControl() {
  const { session, openDialog, signOut } = useAuth();
  if (!session)
    return (
      <button type="button" className="btn btn--small" onClick={openDialog}>
        Sign in
      </button>
    );
  return (
    <div className="who">
      <span className="who__name">
        {session.name} <span className={`tag ${session.role === 'attending' ? 'tag--accent' : ''}`}>{session.role}</span>
      </span>
      <button type="button" className="btn btn--ghost btn--small" onClick={signOut}>
        Sign out
      </button>
    </div>
  );
}

export function Layout() {
  const { session } = useAuth();
  const meta = useMeta();
  const location = useLocation();
  const mainRef = useRef<HTMLElement>(null);
  const first = useRef(true);
  const show3dUpload = meta.status === 'ok' && model3d(meta.data)?.status === 'active';

  // Move focus to the main region on navigation so keyboard and screen-reader users land on the new page.
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    mainRef.current?.focus();
    window.scrollTo(0, 0);
  }, [location.pathname]);

  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <div className="notice" role="note">
        <div className="container notice__inner">
          <span>
            <strong>Research prototype</strong> — not for clinical use.<span className="notice__extra"> Do not upload identifiable patient data.</span>
          </span>
          {isMock && <span className="tag tag--mock">MOCK DATA mode</span>}
        </div>
      </div>
      <header className="site-header">
        <div className="container site-header__inner">
          <NavLink to="/" className="brand" aria-label="Sulcus home">
            <Logo />
            <span>Sulcus</span>
          </NavLink>
          <nav aria-label="Main" className="nav">
            <ul>
              <li><NavLink to="/slice">Slice analysis</NavLink></li>
              <li><NavLink to="/cases">Case library</NavLink></li>
              <li><NavLink to="/evidence">Evidence</NavLink></li>
              {show3dUpload && <li><NavLink to="/upload">3D upload</NavLink></li>}
              {session?.role === 'attending' && <li><NavLink to="/admin">Audit</NavLink></li>}
            </ul>
          </nav>
          <div className="site-header__actions">
            <ThemeToggle />
            <AuthControl />
          </div>
        </div>
      </header>
      {isMock && <MockPanel />}
      <main id="main" ref={mainRef} tabIndex={-1} className="container main">
        <Suspense fallback={<Loading label="Loading view…" />}>
          <Outlet />
        </Suspense>
      </main>
      <footer className="site-footer">
        <div className="container site-footer__inner">
          <span>Sulcus {meta.status === 'ok' ? `v${meta.data.app_version}` : ''} · research use only</span>
          <span className="muted">Outputs are model estimates with stated uncertainty, not diagnoses.</span>
        </div>
      </footer>
      <SignInDialog />
    </div>
  );
}
