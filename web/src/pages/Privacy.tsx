import { Link } from 'react-router';
import { useTitle } from '../lib/useTitle';

/** What happens to a scan, stated precisely enough to check. Keep in step with api/ and src/engine/. */
export default function Privacy() {
  useTitle('Privacy & data');
  return (
    <div className="page prose-page">
      <header className="page-head">
        <p className="eyebrow">Privacy &amp; data</p>
        <h1>Where your scan goes</h1>
        <p className="lede">
          Sulcus is built so it does not need to hold anyone's medical images. Below is exactly what happens in each mode, and how to check
          it yourself.
        </p>
      </header>

      <div className="flow">
        <section className="flow__col panel">
          <p className="eyebrow">Default for PNG and JPEG</p>
          <h2>On this device</h2>
          <ol>
            <li>Your browser downloads the model once (about 20 MB, int8) and keeps it in its cache.</li>
            <li>The image is decoded, analysed and drawn inside your browser, in a background thread.</li>
            <li>
              <strong>No request carries the image or the result.</strong> The page still fetches its own code, the model files and public
              test-set data.
            </li>
          </ol>
          <p className="small faint">
            The model file is checked against its SHA-256 before use. Its agreement with the server model is published on the Evidence
            page.
          </p>
        </section>
        <section className="flow__col panel">
          <p className="eyebrow">DICOM, NIfTI, MAT, or by choice</p>
          <h2>On the server</h2>
          <ol>
            <li>You are asked first. The file is sent over HTTPS (TLS) to the Sulcus server on Hugging Face Spaces.</li>
            <li>
              It is analysed in memory and discarded when the request ends. It is never stored in a database or file store (a file over 1 MB
              is buffered in a temporary file for the length of the request, then deleted).
            </li>
            <li>
              One audit record is kept in the server&rsquo;s memory, and lost when it restarts: time, “anonymous”, the predicted label and whether the model answered. No image, file name, IP
              address or measurement.
            </li>
          </ol>
          <p className="small faint">
            The hosting platform may keep standard request logs (time, path, IP address) for a short period. They never contain the
            file.
          </p>
        </section>
      </div>

      <section>
        <h2>History on this device</h2>
        <p>
          Analyses of your own scans are kept in this browser's storage (IndexedDB) so you can reopen, annotate, print or download them.
          They are not uploaded or synced. Turn this off or erase everything on the <Link to="/history">History</Link> page; clearing your
          browser data also removes them. Samples are never saved.
        </p>
        <p>
          A scan shared to the installed app from another app is held in the app's cache only until Slice analysis opens it, then
          deleted.
        </p>
      </section>

      <section>
        <h2>Check it yourself</h2>
        <ol>
          <li>Open your browser's developer tools, Network tab, and clear it.</li>
          <li>Choose “On this device” in Slice analysis and analyse a PNG.</li>
          <li>
            Look for any request with a body: there is none. Requests to <code className="mono">/api/v2/slice/analyze</code> only appear
            in server mode.
          </li>
        </ol>
      </section>

      <section>
        <h2>Also</h2>
        <ul>
          <li>No analytics, advertising or third-party scripts. Every file the app loads comes from its own address.</li>
          <li>Pages are sent with a strict Content Security Policy, HSTS, and headers that stop other sites framing or embedding them.</li>
          <li>Server analysis is rate limited per client to keep the service available for everyone.</li>
          <li>
            Sulcus is a research prototype and holds no compliance certification (such as HIPAA or GDPR attestations). Do not use it for
            clinical decisions, and use anonymised images.
          </li>
        </ul>
      </section>
    </div>
  );
}
