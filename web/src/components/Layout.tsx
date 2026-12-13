import { Suspense, useEffect, useRef, useState } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router';
import { useAuth } from '../auth/AuthContext';
import { isMock } from '../lib/format';
import { model3d, useMeta } from '../lib/MetaContext';
import { Logo } from './Logo';
import { MockPanel } from './MockPanel';
import { SignInDialog } from './SignInDialog';
import { Loading } from './Status';
import { ThemeToggle } from './ThemeToggle';

const REPO = 'https://github.com/AadityaUniyal/Brain_Tumourr';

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
  const [menuOpen, setMenuOpen] = useState(false);
  // The 3D case library and upload only appear once the 3D model is trained; until then they would be empty pages.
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

  // The phone menu closes on navigation and on Escape.
  useEffect(() => setMenuOpen(false), [location.pathname]);
  useEffect(() => {
    if (!menuOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setMenuOpen(false);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [menuOpen]);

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
          <nav aria-label="Main" id="main-nav" className={`nav ${menuOpen ? 'is-open' : ''}`}>
            <ul>
              <li><NavLink to="/slice">Slice analysis</NavLink></li>
              <li><NavLink to="/explorer">Test-set explorer</NavLink></li>
              <li><NavLink to="/evidence">Evidence</NavLink></li>
              {show3dUpload && <li><NavLink to="/cases">Case library</NavLink></li>}
              {show3dUpload && <li><NavLink to="/upload">3D upload</NavLink></li>}
              {session?.role === 'attending' && <li><NavLink to="/admin">Audit</NavLink></li>}
            </ul>
          </nav>
          <div className="site-header__actions">
            <button
              type="button"
              className="btn btn--small btn--ghost nav-toggle"
              aria-expanded={menuOpen}
              aria-controls="main-nav"
              onClick={() => setMenuOpen((o) => !o)}
            >
              {menuOpen ? 'Close' : 'Menu'}
            </button>
            <ThemeToggle />
            <AuthControl />
          </div>
        </div>
      </header>
      {isMock && <MockPanel />}
      <main id="main" ref={mainRef} tabIndex={-1} className="main">
        <Suspense fallback={<div className="page"><Loading label="Loading view…" /></div>}>
          <Outlet />
        </Suspense>
      </main>
      <footer className="site-footer">
        <div className="container">
          <div className="site-footer__inner">
            <div>
              <Link to="/" className="brand" aria-label="Sulcus home">
                <Logo />
                <span>Sulcus</span>
              </Link>
              <p className="small" style={{ marginTop: 12, maxWidth: '38ch' }}>
                A brain tumour MRI model that reports how sure it is and declines to answer when it should. Outputs are model
                estimates with stated uncertainty, not diagnoses.
              </p>
            </div>
            <div>
              <h3>Product</h3>
              <ul>
                <li><Link to="/slice">Slice analysis</Link></li>
                <li><Link to="/explorer">Test-set explorer</Link></li>
                {show3dUpload && <li><Link to="/cases">Case library (3D)</Link></li>}
              </ul>
            </div>
            <div>
              <h3>Evidence</h3>
              <ul>
                <li><Link to="/evidence#slice-ev">Test-set results</Link></li>
                <li><Link to="/evidence#sel-ev">Uncertainty &amp; abstention</Link></li>
                <li><Link to="/evidence#ood-ev">Out-of-distribution</Link></li>
                <li><Link to="/evidence#wd-ev">Withdrawn models</Link></li>
              </ul>
            </div>
            <div>
              <h3>Engineering</h3>
              <ul>
                <li><a href={REPO} target="_blank" rel="noreferrer">Source code ↗</a></li>
                <li><a href="/docs" target="_blank" rel="noreferrer">API reference ↗</a></li>
                <li><a href="/health" target="_blank" rel="noreferrer">Service health ↗</a></li>
              </ul>
            </div>
          </div>
          <div className="site-footer__base">
            <span className="mono">Sulcus {meta.status === 'ok' ? `v${meta.data.app_version}` : ''} · research use only</span>
            <span>Data: Figshare brain tumour dataset (Cheng et al., CC BY 4.0) · Served on Azure Container Apps</span>
          </div>
        </div>
      </footer>
      <SignInDialog />
    </div>
  );
}
