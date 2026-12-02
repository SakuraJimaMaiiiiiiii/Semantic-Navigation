"""Own the search image/video subprocess; keep the original image launcher intact."""
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from detections.sam3_process import SAM3ServiceProcess, ensure_checkpoint


class SearchSAM3ServiceProcess(SAM3ServiceProcess):
    def __init__(self, url):
        super().__init__(url)
        self.log = None
        self.startup_error = None

    def start(self):
        if self.ready():
            print('--- 复用已启动的 SAM3 服务；视频能力按服务接口检测 ----', flush=True)
            return
        root = Path(__file__).resolve().parents[1]
        checkpoint = ensure_checkpoint(root)
        self.log = tempfile.TemporaryFile()
        print('--- 正在加载搜索专用 SAM3 图像/视频共享模型并预热 ----', flush=True)
        try:
            self.process = subprocess.Popen([sys.executable, '-u',
                str(root/'tools/sam3_search_service.py'), '--checkpoint', str(checkpoint),
                '--port', str(self.port)], cwd=str(root), stdout=self.log, stderr=subprocess.STDOUT)
            deadline = time.monotonic()+180.
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    self.log.seek(0)
                    detail = self.log.read()[-4000:].decode('utf-8', errors='replace')
                    raise RuntimeError(detail.strip().splitlines()[-1] if detail.strip() else 'video service exited')
                if self.ready():
                    print('--- SAM3 目标视频跟踪已就绪；图像检测优先 ----', flush=True)
                    return
                time.sleep(.25)
            raise TimeoutError('SAM3 search video startup timed out')
        except Exception as error:
            self.startup_error = f'{type(error).__name__}: {error}'
            self.close()
            print(f'--- 视频服务未就绪，使用原图像检测与光流：{self.startup_error[:240]} ----', flush=True)
            super().start()
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            super().close()
        finally:
            if self.log is not None:
                self.log.close()
                self.log = None
