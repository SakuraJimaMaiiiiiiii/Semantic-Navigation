"""Hide a routine vehicle diagnostic only for the search entry point."""
from contextlib import contextmanager, redirect_stdout
import sys
import threading
from navigation.terminal_progress import MotionProgress


class SearchProgress(MotionProgress):
    """Show task phases once instead of low-level planner status changes."""
    def __init__(self, stream=None):
        super().__init__(stream)
        self.phase = '寻找中'
        self.shown_phase = None

    def set_phase(self, phase):
        with self._lock:
            self.phase = phase
            if self.enabled and phase != self.shown_phase:
                self.stream.write(phase+'\n')
                self.stream.flush()
                self.shown_phase = phase

    def _update(self, status, *, moving=True, detail=None):
        if status == 'return_route':
            self.phase = '返航中'
        self.set_phase(self.phase)


def set_search_phase(vehicle, phase):
    display = getattr(vehicle, '_motion_progress_display', None)
    if isinstance(display, SearchProgress):
        display.set_phase(phase)


class SearchConsole:
    def __init__(self, stream):
        self.stream = stream
        self.local = threading.local()

    def write(self, text):
        # This controller prints the entire diagnostic in one write, then a
        # separate newline. Do not mute failures or other map-related messages.
        if text.startswith('--- 位置航点控制：map_revision_changed；'):
            self.local.skip_newline = not text.endswith('\n')
            return len(text)
        if getattr(self.local, 'skip_newline', False):
            self.local.skip_newline = False
            if text == '\n':
                return len(text)
        return self.stream.write(text)

    def flush(self):
        return self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextmanager
def filter_revision_messages():
    with redirect_stdout(SearchConsole(sys.stdout)):
        yield
