"""Send the UE scene request before target input; start sensors/flight later."""
import re
from navigation.target import SemanticTargetRequest

HELP = ('输入搜索目标，例如 vehicle、red vehicle、vehicle red、红色车辆，'
        '红色SUV、白色轿车、red suv、white sedan，'
        '或当前运行实例 ID vehicle_03。\n'
        '场景请求已发送；help：帮助；quit / 退出：取消搜索启动。'
        '识别并可靠定位后自动安全接近，接近结束后悬停等待命令。')
COLORS = {'红色':'red', '蓝色':'blue', '绿色':'green', '黄色':'yellow',
          '白色':'white', '黑色':'black', '灰色':'gray', '橙色':'orange',
          '紫色':'purple', '棕色':'brown'}
CLASSES = {'车辆':'vehicle', '汽车':'vehicle', '车':'vehicle', '灭火器':'fire extinguisher',
           '消防柜':'fire cabinet', '出口标志':'exit sign', '出口门':'exit door', '柱子':'column'}
ENGLISH_CLASSES = {'vehicle', 'car', 'truck', 'bus', 'van', 'column',
                   'fire extinguisher', 'fire cabinet', 'exit sign', 'exit door', 'signboard'}


def parse_target(line):
    text = line.strip().lower()
    if text in {'quit', 'exit', '退出'}:
        return None
    if re.fullmatch(r'[a-z][a-z0-9_]*_\d+', text):
        return SemanticTargetRequest(instance_id=text)
    color = None
    for chinese, english in COLORS.items():
        if chinese in text:
            color, text = english, text.replace(chinese, ' ').strip()
            break
    words = text.split()
    for value in COLORS.values():
        if value in words:
            if color is not None:
                raise ValueError('每次只搜索一种颜色。')
            color = value
            words.remove(value)
            break
    category = ' '.join(words)
    from .search_vehicle_types import VehicleSearchRequest
    style={'轿车':'sedan','普通轿车':'sedan','sedan':'sedan','sedan car':'sedan',
           'suv':'suv','运动型多用途车':'suv','sport utility vehicle':'suv'}.get(category)
    if style is not None:
        return VehicleSearchRequest(class_name='car',color=color,vehicle_type=style)
    category = CLASSES.get(category, category)
    if category not in ENGLISH_CLASSES:
        raise ValueError('请输入目标类别，例如 vehicle 或 red vehicle；help 查看帮助。')
    if color and category not in {'vehicle','car','truck','bus','van'}:
        raise ValueError('当前颜色筛选仅支持车辆。')
    return SemanticTargetRequest(class_name=category, color=color)


def prepare_search_target(args, *, sender=None, reader=None, writer=print):
    """Called once with the control port held, before SAM3/runtime startup.

    The sender validates delivery to UE, not completion of scene generation.
    A failed send must never fall through to input or flight startup.
    """
    if sender is None:
        from application import WebSocketRequestSender
        sender = WebSocketRequestSender()
    sender.send_when_ue_ready()
    writer('场景请求已转发给 UE，请确认场景生成后输入搜索目标。')
    if args.target_request is None:
        args.target_request = read_target(reader=reader, writer=writer)
    return args.target_request is not None


def read_target(reader=None, writer=print):
    reader = input if reader is None else reader
    writer(HELP)
    while True:
        try:
            line = reader('\n请输入搜索目标：')
        except (EOFError, KeyboardInterrupt):
            writer('已取消搜索启动。')
            return None
        if line.strip().lower() in {'help', '帮助'}:
            writer(HELP)
            continue
        try:
            target = parse_target(line)
        except ValueError as error:
            writer(str(error))
            continue
        if target is None:
            writer('已取消搜索启动。')
        else:
            writer('搜索目标：'+(target.instance_id or ' '.join(
                value for value in (target.color,getattr(target,'vehicle_type',None) or target.class_name) if value)))
        return target
