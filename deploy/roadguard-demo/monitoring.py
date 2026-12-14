"""Metrics from actual API responses, no image contents or personal data retained."""
import json
import math
from time import perf_counter
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

REQUESTS = Counter('roadguard_http_requests', 'Completed HTTP requests', ['route', 'method', 'status'])
LATENCY = Histogram('roadguard_http_duration_seconds', 'HTTP response latency', ['route'], buckets=(.01,.05,.1,.25,.5,1,2,5,10,30,60))
PRED = Counter('roadguard_predictions', 'Successful JSON prediction responses', ['model'])
EMPTY = Counter('roadguard_empty_predictions', 'Predictions with no detections', ['model'])
CLASSES = Counter('roadguard_detected_objects', 'Detected objects, not ground truth', ['model','class_name'])
CONF = Histogram('roadguard_detection_confidence', 'Confidence of returned detections', ['model'], buckets=(.25,.35,.5,.65,.8,.9,.95,1))
ENGINE = Histogram('roadguard_inference_seconds', 'Reported engine latency', ['model'], buckets=(.01,.05,.1,.25,.5,1,2,5,10,30,60))
MONERR = Counter('roadguard_monitor_parse_errors', 'Prediction responses not parsed by instrumentation')
CLASS_NAMES = ('D00','D10','D20','D40')
ROUTES = {'/health','/model/metadata','/predict','/predict/visualize'}
for model in ('B2','B5_DG'):
    PRED.labels(model); EMPTY.labels(model); CONF.labels(model); ENGINE.labels(model)
    for label in CLASS_NAMES: CLASSES.labels(model,label)


def record_prediction(raw):
    doc = json.loads(raw)
    model = doc['model_version']
    if model not in ('B2','B5_DG') or doc.get('backend') != 'onnxruntime':
        raise ValueError('Unexpected model/backend')
    detections = doc['detections']
    ms = float(doc['inference_ms'])
    if not isinstance(detections,list) or not math.isfinite(ms) or ms < 0:
        raise ValueError('Invalid prediction')
    checked = []
    for d in detections:
        label, confidence = d['class_name'], float(d['confidence'])
        if label not in CLASS_NAMES or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('Invalid detection')
        checked.append((label,confidence))
    PRED.labels(model).inc()
    ENGINE.labels(model).observe(ms/1000)
    if not checked: EMPTY.labels(model).inc()
    for label, confidence in checked:
        CLASSES.labels(model,label).inc()
        CONF.labels(model).observe(confidence)


class Monitor:
    """ASGI wrapper: captures only successful JSON prediction bodies (bounded)."""
    def __init__(self, app): self.app = app
    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        path = scope.get('path','')
        method = scope.get('method','GET')
        if path == '/metrics' and method == 'GET':
            body = generate_latest()
            await send({'type':'http.response.start','status':200,'headers':[(b'content-type',CONTENT_TYPE_LATEST.encode()),(b'content-length',str(len(body)).encode())]})
            await send({'type':'http.response.body','body':body})
            return
        route = path if path in ROUTES else 'other'
        method = method if method in ('GET','POST','OPTIONS') else 'other'
        start = perf_counter()
        status, capture, overflow = 500, False, False
        buf = bytearray()
        async def monitored_send(message):
            nonlocal status, capture, overflow
            if message['type'] == 'http.response.start':
                status = message['status']
                capture = route == '/predict' and method == 'POST' and status == 200
            elif message['type'] == 'http.response.body' and capture:
                part = message.get('body',b'')
                if not overflow and len(buf)+len(part) <= 1024*1024:
                    buf.extend(part)
                else:
                    overflow = True
                    buf.clear()
            await send(message)
        try:
            await self.app(scope,receive,monitored_send)
        finally:
            REQUESTS.labels(route,method,str(status)).inc()
            LATENCY.labels(route).observe(perf_counter()-start)
            if capture:
                try:
                    if overflow: raise ValueError('Response too large')
                    record_prediction(buf)
                except (ValueError, TypeError, KeyError, OverflowError):
                    MONERR.inc()
