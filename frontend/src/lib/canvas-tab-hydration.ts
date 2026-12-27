export function canvasTabNeedsHydration(tab: {
  record?: unknown;
  loading?: boolean;
  error?: string | null;
}): boolean {
  return !tab.record && !tab.loading && !tab.error;
}