import assert from 'node:assert/strict';
import test from 'node:test';
import React, { act, useCallback, useEffect, useRef } from 'react';
import { createRoot } from 'react-dom/client';
import { JSDOM } from 'jsdom';
import { canvasTabNeedsHydration } from '../src/lib/canvas-tab-hydration.ts';

test('canvasTabNeedsHydration distinguishes unloaded, loading, loaded, and errored tabs', () => {
  assert.equal(canvasTabNeedsHydration({}), true);
  assert.equal(canvasTabNeedsHydration({ loading: true }), false);
  assert.equal(canvasTabNeedsHydration({ record: { status: 'ok' } }), false);
  assert.equal(canvasTabNeedsHydration({ error: 'failed' }), false);
});

test('hydration effect matches ResearchCanvasWorkspace retry semantics', async () => {
  const dom = new JSDOM('<div id="root"></div>');
  globalThis.window = dom.window;
  globalThis.document = dom.window.document;
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;

  const requests = [];
  const tabs = [{ id: 'canvas-1' }];

  function Harness({ refreshVersion }) {
    const hydratingIds = useRef(new Set());
    const hydrateTab = useCallback(async (canvasId) => {
      if (hydratingIds.current.has(canvasId)) return;
      hydratingIds.current.add(canvasId);
      const tab = tabs.find((item) => item.id === canvasId);
      if (!tab || tab.loading) return;
      tab.loading = true;
      tab.error = null;
      requests.push(canvasId);
      try {
        await globalThis.getThreadCanvas();
        tab.record = { status: 'ok' };
      } catch (err) {
        tab.error = err instanceof Error ? err.message : 'Unable to load canvas';
      } finally {
        tab.loading = false;
        hydratingIds.current.delete(canvasId);
      }
    }, []);

    const tabsNeedingHydration = tabs
      .filter((tab) => canvasTabNeedsHydration(tab))
      .map((tab) => tab.id)
      .join('\0');

    useEffect(() => {
      if (!tabsNeedingHydration) return;
      for (const tabId of tabsNeedingHydration.split('\0')) {
        if (tabId) void hydrateTab(tabId);
      }
    }, [hydrateTab, tabsNeedingHydration]);

    useEffect(() => {
      if (refreshVersion <= 0) return;
      hydratingIds.current.clear();
      for (const tab of tabs) {
        void hydrateTab(tab.id);
      }
    }, [hydrateTab, refreshVersion]);

    return null;
  }

  globalThis.getThreadCanvas = () => Promise.reject(new Error('hydration failed'));

  const root = createRoot(document.getElementById('root'));
  const render = async (refreshVersion = 0) => act(async () => root.render(
    React.createElement(Harness, { refreshVersion }),
  ));

  try {
    await render(0);
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    assert.equal(requests.length, 1);
    assert.equal(tabs[0].error, 'hydration failed');
    await act(async () => {
      await Promise.resolve();
    });
    assert.equal(requests.length, 1, 'errored tab must not auto-retry');

    await render(1);
    await act(async () => {
      await Promise.resolve();
    });
    assert.equal(requests.length, 2, 'refreshVersion should trigger another fetch');
  } finally {
    await act(async () => root.unmount());
    dom.window.close();
    delete globalThis.getThreadCanvas;
    delete globalThis.window;
    delete globalThis.document;
    delete globalThis.IS_REACT_ACT_ENVIRONMENT;
  }
});