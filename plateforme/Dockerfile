FROM caf6ffcdab03acr.azurecr.io/aero-predict-api:206e2c8
WORKDIR /srv/aeropredict
ENV PORT=7860 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 AP_CLOUD=1
COPY --chown=aero:aero server/ ./server/
COPY --chown=aero:aero examples/ ./examples/
USER aero
EXPOSE 7860
HEALTHCHECK --interval=60s --timeout=12s --start-period=45s --retries=3 CMD python -c "import os, urllib.request; urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:7860/api/health',headers={'Host':os.environ.get('AP_AZURE_HOST','127.0.0.1')}),timeout=10)"
CMD ["python", "-m", "uvicorn", "server.main:app", "--host","0.0.0.0","--port","7860","--no-proxy-headers","--no-access-log"]
