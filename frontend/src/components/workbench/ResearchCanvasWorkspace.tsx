import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, Box, Button, CircularProgress, Typography } from '@mui/material';
import DashboardOutlinedIcon from '@mui/icons-material/DashboardOutlined';
import PictureAsPdfOutlinedIcon from '@mui/icons-material/PictureAsPdfOutlined';
import ArticleOutlinedIcon from '@mui/icons-material/ArticleOutlined';
import { getThreadCanvas } from '../../lib/canvas-api';
import { canvasTabNeedsHydration } from '../../lib/canvas-tab-hydration';
import type { DocumentCanvasCitationTarget } from '../../lib/canvas-spec';
import { buildCanvasWorkspaceDeepLink } from '../../lib/workspace-deep-link.ts';
import CanvasSandboxFrame from '../canvas/CanvasSandboxFrame';
import { isCanvasSpecV2 } from '../../lib/canvas-spec';
import NestedInstanceTabs from './NestedInstanceTabs';
import InstanceTabCloseLabel from './InstanceTabCloseLabel';
import WorkspaceEmptyState from './WorkspaceEmptyState';
import type { CanvasRunTab } from './useCanvasTabs';
import { dispatchCanvasComposerSeed, formatCanvasSectionFollowUpPrompt } from '../../lib/canvas-composer-bridge';
import { exportCanvasMarkdown, exportCanvasPdfFromHtml } from '../../lib/canvas-export';

const copyTextToClipboard = async (text: string) => {
  try {
    await navigator.clipboard?.writeText(text);
  } catch {
    window.prompt('Copy link', text);
  }
};

export default function ResearchCanvasWorkspace({
  threadId,
  projectId = null,
  canvasTabs,
  activeCanvasId,
  onActiveCanvasChange,
  onCloseCanvas,
  onOpenDocumentCitation,
  onCanvasTabUpdate,
  refreshVersion = 0,
  darkMode = false,
  allowedFileHashes = [],
}: {
  threadId: string | null;
  projectId?: string | null;
  canvasTabs: CanvasRunTab[];
  activeCanvasId: string | null;
  onActiveCanvasChange: (canvasId: string) => void;
  onCloseCanvas: (canvasId: string) => void;
  onOpenDocumentCitation?: (target: DocumentCanvasCitationTarget) => void;
  onCanvasTabUpdate: (canvasId: string, patch: Partial<CanvasRunTab>) => void;
  refreshVersion?: number;
  darkMode?: boolean;
  allowedFileHashes?: string[];
}) {
  const [printRequestId, setPrintRequestId] = useState(0);
  const [followUpError, setFollowUpError] = useState<string | null>(null);
  const hydratingIds = useRef(new Set<string>());

  const hydrateTab = useCallback(async (canvasId: string) => {
    if (!threadId || hydratingIds.current.has(canvasId)) return;
    hydratingIds.current.add(canvasId);
    onCanvasTabUpdate(canvasId, { loading: true, error: null });
    try {
      const record = await getThreadCanvas(threadId, canvasId);
      onCanvasTabUpdate(canvasId, {
        title: record.title,
        record,
        loading: false,
        error: null,
      });
    } catch (err) {
      onCanvasTabUpdate(canvasId, {
        loading: false,
        error: err instanceof Error ? err.message : 'Unable to load canvas',
      });
    } finally {
      hydratingIds.current.delete(canvasId);
    }
  }, [onCanvasTabUpdate, threadId]);

  const tabsNeedingHydration = canvasTabs
    .filter((tab) => canvasTabNeedsHydration(tab))
    .map((tab) => tab.id)
    .join('\0');

  useEffect(() => {
    if (!threadId || !tabsNeedingHydration) return;
    for (const tabId of tabsNeedingHydration.split('\0')) {
      if (tabId) void hydrateTab(tabId);
    }
  }, [hydrateTab, tabsNeedingHydration, threadId]);

  const canvasTabIds = canvasTabs.map((tab) => tab.id).join('\0');

  useEffect(() => {
    if (!threadId || refreshVersion <= 0) return;
    hydratingIds.current.clear();
    for (const tabId of canvasTabIds.split('\0')) {
      if (tabId) void hydrateTab(tabId);
    }
  }, [canvasTabIds, hydrateTab, refreshVersion, threadId]);

  const activeTab = canvasTabs.find((tab) => tab.id === activeCanvasId) || canvasTabs[0] || null;
  const activeSpec = activeTab?.record && isCanvasSpecV2(activeTab.record.spec)
    ? activeTab.record.spec
    : null;

  const handleFollowUp = useCallback((payload: { canvasId: string; sectionTitle: string; excerpt: string }) => {
    const canvasId = (activeTab?.id || payload.canvasId || '').trim();
    if (!canvasId) {
      setFollowUpError('Canvas id is missing; cannot seed a follow-up.');
      return;
    }
    if (!activeTab?.record || activeTab.record.status !== 'ok' || !isCanvasSpecV2(activeTab.record.spec)) {
      setFollowUpError('Ask follow-up is only available for a loaded v2 canvas in good standing.');
      return;
    }
    setFollowUpError(null);
    const sectionTitle = payload.sectionTitle;
    const excerpt = payload.excerpt;
    dispatchCanvasComposerSeed({
      text: formatCanvasSectionFollowUpPrompt(canvasId, sectionTitle, excerpt),
      canvasId,
      sectionTitle,
      excerpt,
    });
  }, [activeTab]);

  const handleExportMarkdown = useCallback(() => {
    if (!activeSpec) return;
    exportCanvasMarkdown(activeSpec);
  }, [activeSpec]);

  const handleExportPdf = useCallback(() => {
    if (!activeSpec) return;
    const requestPrint = () => setPrintRequestId((value) => value + 1);
    requestPrint();
  }, [activeSpec]);

  const handlePrintHtml = useCallback((payload: { title: string; html: string }) => {
    exportCanvasPdfFromHtml(payload.title || activeSpec?.title || 'Research canvas', payload.html);
  }, [activeSpec?.title]);

  const onOpenDocument = useCallback((payload: { documentId: string; page?: number | null }) => {
    if (!onOpenDocumentCitation) return;
    onOpenDocumentCitation({
      fileHash: payload.documentId,
      sentenceId: null,
      page: payload.page ?? null,
      play: false,
    });
  }, [onOpenDocumentCitation]);

  const onCiteClick = useCallback((citeId: string) => {
    if (!activeTab?.record || !isCanvasSpecV2(activeTab.record.spec) || !onOpenDocumentCitation) return;
    const cite = activeTab.record.spec.citations?.find((item) => item.cite_id === citeId);
    if (cite?.kind === 'document' && cite.file_hash) {
      onOpenDocumentCitation({
        fileHash: cite.file_hash,
        sentenceId: cite.sentence_id ?? null,
      });
    }
  }, [activeTab?.record, onOpenDocumentCitation]);

  if (!threadId) {
    return (
    <Box sx={{ height: '100%', display: 'grid', placeItems: 'center', p: 3, bgcolor: darkMode ? '#222' : 'grey.50', color: 'text.secondary' }}>
        <Typography>Open a thread to view research canvases.</Typography>
      </Box>
    );
  }

  const nestedTabs = canvasTabs.map((tab) => ({
    id: tab.id,
    label: (
      <InstanceTabCloseLabel
        title={tab.title}
        copyLinkTooltip="Copy canvas link"
        onCopyLink={threadId ? async () => {
          const url = buildCanvasWorkspaceDeepLink({
            threadId,
            projectId,
            canvasId: tab.id,
          });
          await copyTextToClipboard(url);
        } : undefined}
        onClose={() => onCloseCanvas(tab.id)}
        closeTooltip="Close canvas"
      />
    ),
  }));

  const exportActions = activeSpec ? (
    <>
      <Button size="small" startIcon={<ArticleOutlinedIcon />} onClick={handleExportMarkdown}>
        Export Markdown
      </Button>
      <Button size="small" startIcon={<PictureAsPdfOutlinedIcon />} onClick={handleExportPdf}>
        Export PDF
      </Button>
    </>
  ) : null;

  return (
    <Box sx={{ height: '100%', minHeight: 0, display: 'grid', bgcolor: darkMode ? '#222' : 'grey.50', gridTemplateRows: canvasTabs.length > 0 ? 'auto minmax(0, 1fr)' : 'minmax(0, 1fr)' }}>
      {canvasTabs.length > 0 ? (
        <NestedInstanceTabs
          tabs={nestedTabs}
          activeId={activeTab?.id || null}
          onActiveChange={onActiveCanvasChange}
          ariaLabel="Open canvases"
          trailingAction={exportActions}
        />
      ) : null}
      <Box sx={{ minHeight: 0, overflow: 'auto', bgcolor: darkMode ? '#222' : 'grey.50' }}>
        {activeTab?.error ? (
          <Typography color="error" sx={{ p: 2 }}>{activeTab.error}</Typography>
        ) : activeTab?.record ? (
          activeTab.record.status === 'unsupported_canvas' ? (
            <Typography color="text.secondary" sx={{ p: 2 }}>
              This research canvas uses a legacy format that is no longer supported. Re-run the agent to publish a new MDX or TSX canvas.
            </Typography>
          ) : activeTab.record.status && activeTab.record.status !== 'ok' ? (
            <Typography color="error" sx={{ p: 2 }}>
              {activeTab.record.canvas_error?.message || 'This canvas could not be loaded.'}
            </Typography>
          ) : isCanvasSpecV2(activeTab.record.spec) ? (
            <>
              {followUpError ? (
                <Alert severity="error" sx={{ m: 2 }} onClose={() => setFollowUpError(null)}>
                  {followUpError}
                </Alert>
              ) : null}
              <CanvasSandboxFrame
                spec={activeTab.record.spec}
                threadId={threadId}
                canvasId={activeTab.id}
                allowedFileHashes={allowedFileHashes}
                themeMode={darkMode ? 'dark' : 'light'}
                onCiteClick={onCiteClick}
                onOpenDocument={onOpenDocument}
                onFollowUp={handleFollowUp}
                onPrintHtml={handlePrintHtml}
                printRequestId={printRequestId}
              />
            </>
          ) : (
            <Typography color="error" sx={{ p: 2 }}>Unsupported canvas payload.</Typography>
          )
        ) : activeTab?.loading ? (
          <Box sx={{ display: 'grid', placeItems: 'center', height: '100%' }}><CircularProgress size={24} /></Box>
        ) : (
          <WorkspaceEmptyState
            icon={<DashboardOutlinedIcon sx={{ fontSize: 48, opacity: 0.4 }} />}
            title="No canvas open"
            description="Open a canvas from chat or deep research to inspect it here. Open canvases stay in the tab strip until you close them."
            maxWidth={420}
            darkMode={darkMode}
          />
        )}
      </Box>
    </Box>
  );
}