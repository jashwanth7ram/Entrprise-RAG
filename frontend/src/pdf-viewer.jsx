import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Minus, Plus } from 'lucide-react';
import { AnnotationMode, GlobalWorkerOptions, getDocument } from 'pdfjs-dist';
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';

GlobalWorkerOptions.workerSrc = workerUrl;

export default function PdfViewer({ source, zoom, onZoomChange }) {
  const scroller = useRef(null);
  const container = useRef(null);
  const canvas = useRef(null);
  const previousZoom = useRef(zoom);
  const [pdf, setPdf] = useState(null);
  const [pageNumber, setPageNumber] = useState(source.page);
  const [pageEntry, setPageEntry] = useState(null);
  const [invalidPage, setInvalidPage] = useState(false);
  const [status, setStatus] = useState('loading');

  useLayoutEffect(() => {
    const scale = zoom / previousZoom.current;
    previousZoom.current = zoom;
    scroller.current.scrollLeft *= scale;
    scroller.current.scrollTop *= scale;
  }, [zoom]);

  useEffect(() => {
    const loading = getDocument({ url: source.url, isEvalSupported: false });
    let closed = false;
    loading.promise.then((document) => {
      if (!closed) setPdf(document);
    }).catch(() => {
      if (!closed) setStatus('error');
    });
    return () => {
      closed = true;
      void loading.destroy();
    };
  }, [source.url]);

  useEffect(() => {
    if (!pdf) return;
    const target = canvas.current;
    const bounds = container.current;
    let closed = false;
    let renderTask;
    let observer;
    let resizeTimer;
    let lastWidth = 0;

    pdf.getPage(pageNumber)
      .then((page) => {
        if (closed) return;
        const natural = page.getViewport({ scale: 1 });
        function paint() {
          const width = bounds.clientWidth;
          if (closed || width <= 0 || width === lastWidth) return;
          lastWidth = width;
          renderTask?.cancel();

          const viewport = page.getViewport({ scale: width / natural.width });
          const density = Math.min(
            window.devicePixelRatio || 1, 2, 4096 / viewport.width, 8192 / viewport.height,
          );
          target.width = Math.ceil(viewport.width * density);
          target.height = Math.ceil(viewport.height * density);
          renderTask = page.render({
            canvas: target,
            viewport,
            transform: density === 1 ? undefined : [density, 0, 0, density, 0, 0],
            annotationMode: AnnotationMode.ENABLE,
          });
          renderTask.promise.then(() => {
            if (!closed) setStatus('ready');
          }).catch((error) => {
            if (!closed && error.name !== 'RenderingCancelledException') setStatus('error');
          });
        }
        observer = new ResizeObserver(() => {
          if (!lastWidth) {
            paint();
            return;
          }
          window.clearTimeout(resizeTimer);
          resizeTimer = window.setTimeout(paint, 90);
        });
        observer.observe(bounds);
      })
      .catch(() => {
        if (!closed) setStatus('error');
      });

    return () => {
      closed = true;
      observer?.disconnect();
      window.clearTimeout(resizeTimer);
      renderTask?.cancel();
    };
  }, [pdf, pageNumber]);

  function resetPageEntry() {
    setPageEntry(null);
    setInvalidPage(false);
  }

  function goToPage(nextPage) {
    resetPageEntry();
    if (nextPage === pageNumber) return;
    scroller.current.scrollTo({ top: 0, left: 0 });
    setStatus('loading');
    setPageNumber(nextPage);
  }

  function jumpToPage(event) {
    event.preventDefault();
    if (!pdf) return;
    const enteredPage = (pageEntry ?? String(pageNumber)).trim();
    const nextPage = Number(enteredPage);
    if (!/^\d+$/.test(enteredPage) || nextPage < 1 || nextPage > pdf.numPages) {
      setInvalidPage(true);
      return;
    }
    goToPage(nextPage);
  }

  return (
    <>
      <div className="pdf-source-toolbar">
        <div className="pdf-tool-group" role="group" aria-label="PDF pages">
          <button
            type="button"
            className="icon-button"
            aria-label="Previous page"
            title="Previous page"
            disabled={!pdf || pageNumber <= 1}
            onClick={() => goToPage(pageNumber - 1)}
          >
            <ChevronLeft size={16} aria-hidden="true" />
          </button>
          <form className="pdf-page-picker" onSubmit={jumpToPage}>
            <input
              type="text"
              inputMode="numeric"
              autoComplete="off"
              aria-label="Page number"
              aria-invalid={invalidPage}
              aria-describedby={invalidPage ? 'pdf-page-error pdf-page-total' : 'pdf-page-total'}
              disabled={!pdf}
              value={pageEntry ?? String(pageNumber)}
              onFocus={(event) => event.currentTarget.select()}
              onChange={(event) => {
                setPageEntry(event.target.value);
                setInvalidPage(false);
              }}
              onBlur={resetPageEntry}
              onKeyDown={(event) => {
                if (event.key === 'Escape') resetPageEntry();
              }}
            />
            <span id="pdf-page-total"> / {pdf?.numPages ?? '…'}</span>
          </form>
          <button
            type="button"
            className="icon-button"
            aria-label="Next page"
            title="Next page"
            disabled={!pdf || pageNumber >= pdf.numPages}
            onClick={() => goToPage(pageNumber + 1)}
          >
            <ChevronRight size={16} aria-hidden="true" />
          </button>
        </div>
        <div className="pdf-tool-group" role="group" aria-label="PDF zoom">
          <button
            type="button"
            className="icon-button"
            aria-label="Zoom out"
            title="Zoom out"
            disabled={zoom === 50}
            onClick={() => onZoomChange((value) => Math.max(50, value - 25))}
          >
            <Minus size={16} aria-hidden="true" />
          </button>
          <output className="pdf-zoom-value" aria-label="PDF zoom level">{zoom}%</output>
          <button
            type="button"
            className="icon-button"
            aria-label="Zoom in"
            title="Zoom in"
            disabled={zoom === 300}
            onClick={() => onZoomChange((value) => Math.min(300, value + 25))}
          >
            <Plus size={16} aria-hidden="true" />
          </button>
        </div>
      </div>
      {invalidPage && (
        <p id="pdf-page-error" className="pdf-page-error" role="alert">
          Enter a page from 1 to {pdf.numPages}.
        </p>
      )}
      <div className="pdf-source-scroll" ref={scroller} aria-busy={status === 'loading'}>
        {status === 'loading' && <p className="pdf-source-status" role="status">Loading PDF…</p>}
        {status === 'error' && <p className="pdf-source-status" role="alert">Folio couldn’t open this PDF page.</p>}
        <div className="pdf-source-sheet" ref={container} style={{ width: `${zoom}%` }}>
          <canvas
            ref={canvas}
            className="pdf-source-canvas"
            hidden={status !== 'ready'}
            role="img"
            aria-label={`${source.filename}, page ${pageNumber}${pageNumber === source.page ? ', with highlights' : ''}`}
          />
        </div>
      </div>
    </>
  );
}
