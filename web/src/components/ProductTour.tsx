import { useRef, useState } from 'react';
import { Link } from 'react-router';
import { TOUR } from '../lib/tourChapters';

const clock = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

/** Browsers that cannot decode VP9 WebM (some Safari versions) get the poster and the transcript instead of a broken player. */
function canPlayWebm(): boolean {
  try {
    return document.createElement('video').canPlayType('video/webm; codecs="vp9"') !== '';
  } catch {
    return false;
  }
}

/**
 * The walkthrough video, recorded from this site by scripts/record_product_video.py. It has no sound and its captions are
 * drawn into the picture, so the chapter list doubles as the transcript: every caption, in order, each one seeking the video.
 * preload="none": nothing but the poster is fetched until the visitor presses play.
 */
export function ProductTour() {
  const video = useRef<HTMLVideoElement>(null);
  const [playable] = useState(canPlayWebm);
  const [now, setNow] = useState(-1);
  const active = now < 0 ? -1 : TOUR.chapters.reduce((k, c, i) => (c.t <= now + 0.05 ? i : k), 0);

  const seek = (t: number) => {
    const v = video.current;
    if (!v) return;
    v.currentTime = t;
    setNow(t);
    try {
      void Promise.resolve(v.play()).catch(() => undefined);
    } catch {
      // Playback can be refused; the controls are still there.
    }
  };

  return (
    <div className="tour">
      <figure className="tour__media">
        {playable ? (
          <video
            ref={video}
            className="tour__video"
            src={TOUR.src}
            poster={TOUR.poster}
            preload="none"
            controls
            playsInline
            width={1280}
            height={720}
            aria-label={`Walkthrough of Sulcus, ${Math.round(TOUR.duration)} seconds, no sound. The transcript follows.`}
            onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)}
          />
        ) : (
          <div className="tour__fallback">
            <img
              src={TOUR.poster}
              width={1280}
              height={720}
              alt="A frame of the walkthrough: a glioma slice dropped on the landing page, analysed in the browser, 96.3% calibrated, with the tumour outlined and 0 files uploaded."
            />
            <p className="small">
              This browser cannot play the video (VP9 WebM). The transcript covers every step, or <Link to="/slice">try it yourself</Link>.
            </p>
          </div>
        )}
        <figcaption className="tour__note small">
          {Math.round(TOUR.duration)} s, no sound. Recorded from this site with the real model. The counter in the corner counts files sent to the
          server during the recording: it stays at 0.
        </figcaption>
      </figure>

      <div className="tour__transcript">
        <h3 className="sub" id="tour-transcript">
          Transcript
        </h3>
        <ol className="tour__chapters" aria-labelledby="tour-transcript">
          {TOUR.chapters.map((c, i) => {
            const body = (
              <>
                <span className="tour__time num">{clock(c.t)}</span>
                <span className="tour__kicker">{c.kicker}</span>
                <span className="tour__text">{c.text}</span>
              </>
            );
            return (
              <li key={c.t} className={i === active ? 'is-active' : undefined}>
                {playable ? (
                  <button type="button" className="tour__chapter" onClick={() => seek(c.t)} aria-current={i === active ? 'step' : undefined}>
                    {body}
                  </button>
                ) : (
                  <div className="tour__chapter">{body}</div>
                )}
              </li>
            );
          })}
        </ol>
      </div>
    </div>
  );
}
