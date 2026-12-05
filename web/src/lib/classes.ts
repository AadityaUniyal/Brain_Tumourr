/** Fixed class -> colour slot (validated categorical slots 1-3). Colour follows the class, never its rank. */
const SLOT: Record<string, string> = {
  Meningioma: 'var(--class-meningioma)',
  Glioma: 'var(--class-glioma)',
  Pituitary: 'var(--class-pituitary)',
};
export const classColor = (name: string) => SLOT[name] ?? 'var(--text-faint)';
