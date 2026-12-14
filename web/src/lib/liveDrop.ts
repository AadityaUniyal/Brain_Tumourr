/**
 * Drop or paste a scan anywhere in the app.
 *
 * A page that can analyse a file in place registers a handler with `useDropTarget` (the landing page replays its
 * scroll sequence on the file; Slice analysis runs it). With no handler registered, the file is parked here and
 * the layout opens Slice analysis, which picks it up with `takePendingFile`.
 */
import { useEffect, useRef } from 'react';

export const SCAN_ACCEPT = '.png,.jpg,.jpeg,.dcm,.nii,.nii.gz,.mat,image/png,image/jpeg,application/dicom';
const SCAN_RE = /\.(png|jpe?g|dcm|nii(\.gz)?|mat)$/i;

/** Accept by MIME type or extension; DICOM files often arrive with no type at all. */
export function isScanFile(f: File): boolean {
  return /^image\/(png|jpe?g)$/.test(f.type) || f.type === 'application/dicom' || SCAN_RE.test(f.name);
}

type Handler = (file: File) => void;
let handler: Handler | null = null;
let pending: File | null = null;

/** Hand a dropped file to the current page. Returns false when no page claimed it (the caller then navigates). */
export function deliverFile(file: File): boolean {
  if (handler) {
    handler(file);
    return true;
  }
  pending = file;
  return false;
}

/** Park a file for Slice analysis, which takes it on opening (the caller navigates there). */
export function parkFile(file: File): void {
  pending = file;
}

export function takePendingFile(): File | null {
  const f = pending;
  pending = null;
  return f;
}

/** Register the page's drop handler while it is mounted. */
export function useDropTarget(fn: Handler) {
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => {
    const h: Handler = (f) => ref.current(f);
    handler = h;
    return () => {
      if (handler === h) handler = null;
    };
  }, []);
}
