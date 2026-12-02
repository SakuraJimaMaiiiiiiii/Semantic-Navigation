"""Bounded asynchronous video RPC; camera/perception/flight never wait for it."""
from dataclasses import asdict
import http.client
import io
import json
import queue
import select
import socket
import threading
import time
from urllib.parse import urlparse

import numpy as np


class VideoTrackingWorker:
    def __init__(self, url):
        parsed = urlparse(url)
        if parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost'}:
            raise ValueError('Video tracking requires the local SAM3 service')
        self.host, self.port = parsed.hostname, parsed.port or 80
        self.jobs, self.results = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.thread = None
        self.lock = threading.Lock()
        self.active_socket = None
        self.state, self.error = 'not_started', None
        self.completed = self.failed = self.busy = self.rejected = 0
        self.last_seconds = None

    @staticmethod
    def _latest(target, item):
        try:
            target.get_nowait()
        except queue.Empty:
            pass
        target.put_nowait(item)

    def submit(self, job):
        with self.lock:
            if self.stop.is_set() or self.state in {'unavailable', 'failed'}:
                return False
            self._latest(self.jobs, job)
            return True

    def poll(self):
        try:
            return self.results.get_nowait()
        except queue.Empty:
            return None

    def clear(self):
        # No cancellation or GPU call in an operator-command callback. Running
        # work is bounded; the caller rejects its old generation on completion.
        with self.lock:
            for target in (self.jobs, self.results):
                try:
                    target.get_nowait()
                except queue.Empty:
                    pass

    def _request(self, method, path, body=None):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=2.)
        if self.stop.is_set():
            raise RuntimeError('video worker closed')
        try:
            connection.connect()
            active = connection.sock
            with self.lock:
                self.active_socket = active
            deadline = time.monotonic()+20.
            if self.stop.is_set():
                raise RuntimeError('video worker closed')
            connection.request(method, path, body, {'Content-Type': 'application/octet-stream'})
            self._wait_socket(active, deadline)
            response = connection.getresponse()
            if response.chunked or response.length is None or not 0 <= response.length <= 1024*1024:
                raise ValueError('Invalid video response framing')
            remaining, chunks = response.length, []
            reader = response.fp
            if remaining:
                active.setblocking(False)
            while remaining:
                if self.stop.is_set():
                    raise RuntimeError('video worker closed')
                chunk = reader.read1(min(65536, remaining))
                if not chunk:
                    self._wait_socket(active, deadline)
                    chunk = reader.read1(min(65536, remaining))
                    if not chunk:
                        raise http.client.IncompleteRead(b''.join(chunks), remaining)
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b''.join(chunks)
            response.close()
            return response.status, data
        finally:
            connection.close()
            with self.lock:
                self.active_socket = None

    def _wait_socket(self, active, deadline):
        # Windows recv may remain blocked after another thread closes it. Wait
        # for readiness in short cancellable intervals before HTTP/body reads.
        while not self.stop.is_set():
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('SAM3 video response deadline exceeded')
            ready, _, _ = select.select([active], [], [], min(.1, remaining))
            if ready:
                return
        raise RuntimeError('video worker closed')

    def start(self):
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._run, name='SearchSAM3VideoRPC', daemon=True)
        self.thread.start()

    def _run(self):
        try:
            status, data = self._request('GET', '/health')
            if status != 200 or json.loads(data).get('tracking_api') != 'sam3_mask_clip/v1':
                with self.lock:
                    self.state, self.error = 'unavailable', 'service_has_no_official_video_api'
                return
            with self.lock:
                self.state = 'ready'
            while not self.stop.is_set():
                try:
                    job = self.jobs.get(timeout=.2)
                except queue.Empty:
                    continue
                if time.monotonic()-job['created_at'] > 2.:
                    continue
                metadata = {key: job[key] for key in
                    ('timestamps', 'packet', 'generation', 'target_id', 'target_aliases')}
                metadata['request'] = asdict(job['request'])
                payload = io.BytesIO()
                np.savez_compressed(payload, bgr=np.asarray(job['images']),
                                    metadata=np.asarray(json.dumps(metadata)))
                started = time.monotonic()
                status, data = self._request('POST', '/track', payload.getvalue())
                with self.lock:
                    self.last_seconds = time.monotonic()-started
                if status == 503:
                    with self.lock:
                        self.busy += 1
                    continue
                if status == 400:
                    # A tiny/ambiguous seed is a rejected clip, not a broken
                    # model. Allow the next real detection to seed again.
                    with self.lock:
                        self.rejected += 1
                    continue
                if status != 200:
                    raise RuntimeError(f'video HTTP {status}: {data.decode("utf-8", errors="replace")[:180]}')
                result = json.loads(data)
                if (not isinstance(result, list) or len(result) != len(job['images'])
                        or any(not isinstance(frame, dict) for frame in result)):
                    raise ValueError('Video response frame count mismatch')
                with self.lock:
                    if self.stop.is_set():
                        return
                    self.completed += 1
                    self._latest(self.results, (job, result))
        except Exception as error:
            with self.lock:
                if not self.stop.is_set():
                    self.failed += 1
                    self.state, self.error = 'failed', f'{type(error).__name__}: {error}'

    def snapshot(self):
        with self.lock:
            return dict(state=self.state, error=self.error, completed_clips=self.completed,
                        failed_clips=self.failed, busy_responses=self.busy,
                        rejected_inputs=self.rejected,
                        last_request_seconds=self.last_seconds)

    @property
    def accepting(self):
        with self.lock:
            return not self.stop.is_set() and self.state not in {'unavailable', 'failed'}

    def close(self):
        self.stop.set()
        with self.lock:
            active = self.active_socket
            if active is not None:
                try:
                    active.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        if self.thread is not None:
            self.thread.join(timeout=2.)
            if self.thread.is_alive():
                raise TimeoutError('SAM3 video RPC did not close')
        self.clear()
        with self.lock:
            self.state = 'closed'
