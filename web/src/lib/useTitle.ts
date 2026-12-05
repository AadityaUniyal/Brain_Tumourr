import { useEffect } from 'react';

export function useTitle(title: string) {
  useEffect(() => {
    document.title = title ? `${title} · Sulcus` : 'Sulcus — brain tumour MRI research prototype';
  }, [title]);
}
