// Apply a saved theme before first paint to avoid a flash. A file, not inline, so the CSP can forbid inline scripts.
try {
  var t = localStorage.getItem('sulcus.theme');
  if (t === 'light' || t === 'dark') document.documentElement.setAttribute('data-theme', t);
} catch (e) {}
