"""Console reader queues commands; only the owning task loop controls motion."""
import queue
import threading


class SearchCommands:
    def __init__(self, reader=None):
        self.reader = input if reader is None else reader
        self.commands = queue.Queue()
        self.started = False
        self.closed = threading.Event()

    def poll(self):
        if not self.started:
            self.started = True
            threading.Thread(target=self._read,daemon=True,name='SearchCommandInput').start()
        try:
            return self.commands.get_nowait()
        except queue.Empty:
            return None

    def _read(self):
        while not self.closed.is_set():
            try:
                line = self.reader('\n请输入新目标，或 continue 继续寻找 / home 返航 / quit 退出：')
            except (EOFError,KeyboardInterrupt):
                line = 'home'
            if self.closed.is_set():
                return
            self.commands.put(line.strip())
            if line.strip().lower() in {'home','quit','退出','返航'}:
                return

    def close(self):
        self.closed.set()


def wait_for_search_command(task, explorer, record):
    from .search_terminal import parse_target
    identity = record['runtime_instance_id']
    explorer.vehicle.hover()
    explorer._hold_for_planning()
    previous_progress = explorer._motion_progress
    explorer._motion_progress = None
    task.waiting_for_command = True
    arrived = bool(task.attempts and task.attempts[-1].get('navigation_arrived'))
    if task.arrival_review is not None:
        arrived=arrived and task.arrival_success
    from .search_console import SearchProgress, set_search_phase
    def status():
        review=task.arrival_review
        label='视觉已确认' if task.confirmed else '接近结束，视觉未确认'
        if arrived and review is not None:
            label=('目标视觉复核通过' if review.visual_confirmed else '视觉复核中')
            label+='；'+('身份已核验' if review.identity_confirmed else '身份未核验')
        if arrived:
            detail=(label if review is not None else '视觉已确认' if task.confirmed else '视觉未确认')
            message=f'已经到达：{identity}（{detail}），等待命令'
        else:
            message='未能到达：'+identity+'，等待命令'
        return label,message
    def publish(label,message):
        if isinstance(getattr(explorer.vehicle,'_motion_progress_display',None), SearchProgress):
            set_search_phase(explorer.vehicle,message)
        else:
            print(message)
        task.session.annotate(identity,state=label+'：悬停等待命令')
    label,message=status()
    publish(label,message)
    try:
        while explorer.clock() < explorer.deadline:
            explorer._check_health()
            line = task.session.search_commands.poll()
            if line is None:
                if task.poll_arrival_review(explorer):
                    new_label,new_message=status()
                    if new_label!=label:
                        label,message=new_label,new_message
                        publish(label,message)
                        explorer._checkpoint()
                explorer.vehicle.wait(.1)
                continue
            command = line.strip().lower()
            if command in {'home','返航','quit','exit','退出'}:
                return 'home',None
            if command in {'continue','继续','继续探索'}:
                return 'continue',None
            if command in {'help','帮助'}:
                print('continue：跳过当前目标继续探索；'
                      '输入新目标如 red vehicle：开始下一搜索；home / quit：返航落地。')
                continue
            try:
                request = parse_target(line)
            except ValueError as error:
                print(str(error))
                continue
            if request is not None:
                return 'new_target',request
        return 'budget_exhausted',None
    finally:
        task.waiting_for_command = False
        explorer._motion_progress = ((explorer.vehicle.get_position().copy(),explorer.clock())
                                     if previous_progress is not None else None)
        explorer.vehicle.hover()
