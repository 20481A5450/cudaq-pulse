import "@testing-library/jest-dom";

// Node 25+ may expose an unusable localStorage in jsdom.
if (typeof globalThis.localStorage?.getItem !== "function") {
  const items = new Map<string, string>();
  const storage: Storage = {
    get length() { return items.size; },
    clear() { items.clear(); },
    getItem(key) { return items.get(String(key)) ?? null; },
    key(index) { return [...items.keys()][index] ?? null; },
    removeItem(key) { items.delete(String(key)); },
    setItem(key, value) { items.set(String(key), String(value)); },
  };

  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: storage,
  });
}

// jsdom has no layout or CSS transform matrices. React Flow reads m22 for its zoom.
if (!window.DOMMatrixReadOnly) {
  Object.defineProperty(window, "DOMMatrixReadOnly", { value: class { readonly m22 = 1; } });
}
