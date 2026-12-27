import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import React, { act, useCallback, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { JSDOM } from 'jsdom';
import ts from 'typescript';
import { canvasTabNeedsHydration } from '../src/lib/canvas-tab-hydration.ts';

const dataUrl = (source) => `data:text/javascript,${encodeURIComponent(source)}`;

const muiStub = dataUrl(`
export const Alert = () => null;
export const Box = ({ children }) => children ?? null;
export const Button = () => null;
export const CircularProgress = () => null;
export const Typography = () => null;
`);

const iconStub = dataUrl('export default function Icon() { return null; }');
const nullComponent = (name) => dataUrl(`export default function ${name}() { return null; }`);
const canvasApiStub = dataUrl(
  'export const getThreadCanvas = (...args) => globalThis.getThreadCanvas(...args);',
);
const canvasSpecStub = dataUrl(`
export const isCanvasSpecV2 = () => false;
`);
const canvasComposerStub = dataUrl(`
export const dispatchCanvasComposerSeed = () => {};
export const formatCanvasSectionFollowUpPrompt = () => "";
`);
const canvasExportStub = dataUrl(`
export const exportCanvasMarkdown = async () => {};
export const exportCanvasPdfFromHtml = async () => {};
`);
const deepLinkStub = dataUrl('export const buildCanvasWorkspaceDeepLink = () => "";');

const workspaceSource = readFileSync(
  new URL('../src/components/workbench/ResearchCanvasWorkspace.tsx', import.meta.url),
  'utf8',
);
const workspaceCompiled = ts.transpileModule(workspaceSource, {
  compilerOptions: {
    module: ts.ModuleKind.ESNext,
    target: ts.ScriptTarget.ES2022,
    jsx: ts.JsxEmit.ReactJSX,
  },
}).outputText
  .replace('from "react/jsx-runtime"', `from '${import.meta.resolve('react/jsx-runtime')}'`)
  .replace("from 'react'", `from '${import.meta.resolve('react')}'`)
  .replace("from '@mui/material'", `from '${muiStub}'`)
  .replace("from '@mui/icons-material/DashboardOutlined'", `from '${iconStub}'`)
  .replace("from '@mui/icons-material/PictureAsPdfOutlined'", `from '${iconStub}'`)
  .replace("from '@mui/icons-material/ArticleOutlined'", `from '${iconStub}'`)
  .replace("from '../../lib/canvas-api'", `from '${canvasApiStub}'`)
  .replace("from '../../lib/canvas-tab-hydration'", `from '${new URL('../src/lib/canvas-tab-hydration.ts', import.meta.url)}'`)
  .replace("from '../../lib/canvas-spec'", `from '${canvasSpecStub}'`)
  .replace("from '../../lib/workspace-deep-link.ts'", `from '${deepLinkStub}'`)
  .replace("from '../canvas/CanvasSandboxFrame'", `from '${nullComponent('CanvasSandboxFrame')}'`)
  .replace("from './NestedInstanceTabs'", `from '${nullComponent('NestedInstanceTabs')}'`)
  .replace("from './InstanceTabCloseLabel'", `from '${nullComponent('InstanceTabCloseLabel')}'`)
  .replace("from './WorkspaceEmptyState'", `from '${nullComponent('WorkspaceEmptyState')}'`)
  .replace("from '../../lib/canvas-composer-bridge'", `from '${canvasComposerStub}'`)
  .replace("from '../../lib/canvas-export'", `from '${canvasExportStub}'`);

const { default: ResearchCanvasWorkspace } = await import(dataUrl(workspaceCompiled));

test('canvasTabNeedsHydration distinguishes unloaded, loading, loaded, and errored tabs', () => {
  assert.equal(canvasTabNeedsHydration({}), true);
  assert.equal(canvasTabNeedsHydration({ loading: true }), false);
  assert.equal(canvasTabNeedsHydration({ record: { status: 'ok' } }), false);
  assert.equal(canvasTabNeedsHydration({ error: 'failed' }), false);
});

test('ResearchCanvasWorkspace hydration retries only on refreshVersion', async () => {
  const dom = new JSDOM('<div id="root"></div>');
  globalThis.window = dom.window;
  globalThis.document = dom.window.document;
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;

  const requests = [];
  globalThis.getThreadCanvas = () => {
    requests.push('fetch');
    return Promise.reject(new Error('hydration failed'));
  };

  let latestTabs = [{ id: 'canvas-1', title: 'Canvas' }];

  function Host({ refreshVersion }) {
    const [canvasTabs, setCanvasTabs] = useState(() => latestTabs);
    const onCanvasTabUpdate = useCallback((canvasId, patch) => {
      setCanvasTabs((tabs) => {
        latestTabs = tabs.map((tab) => (tab.id === canvasId ? { ...tab, ...patch } : tab));
        return latestTabs;
      });
    }, []);
    return React.createElement(ResearchCanvasWorkspace, {
      threadId: 'thread-1',
      canvasTabs,
      activeCanvasId: 'canvas-1',
      onActiveCanvasChange: () => {},
      onCloseCanvas: () => {},
      onCanvasTabUpdate,
      refreshVersion,
    });
  }

  const root = createRoot(document.getElementById('root'));
  const render = async (refreshVersion = 0) => act(async () => root.render(
    React.createElement(Host, { refreshVersion }),
  ));

  try {
    await render(0);
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    assert.equal(requests.length, 1);
    assert.equal(latestTabs[0].error, 'hydration failed');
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