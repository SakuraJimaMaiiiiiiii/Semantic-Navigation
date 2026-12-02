"""Bounded local SAM3 colour comparison using actual returned labelled scores."""
from dataclasses import replace
import numpy as np

from .search_color_fusion import COLORS


def compare_vehicle_colors(detector, image, detection, pixels, requested, *, region=None):
    """Compare at most three colours for one crop; never produce mapping input."""
    if requested not in COLORS:
        return None
    colors=[requested]
    for color,_ in sorted(pixels.items(),key=lambda item:(-item[1],item[0])):
        if color in COLORS and color not in colors:
            colors.append(color)
        if len(colors)>=3:
            break
    if region is not None:
        # Even a pure-colour crop needs actual competing queries for agreement.
        for color in ('gray', 'blue', 'red', 'black', 'white'):
            if len(colors) >= 3:break
            if color not in colors:colors.append(color)
    if len(colors)<2:
        return None
    if region is not None:
        crop = region.pixels
        x1,y1,x2,y2 = region.box
    else:
        h,w=image.shape[:2]
        x1,y1,x2,y2=map(int,detection.box)
        x1,x2=np.clip([x1,x2],0,w);y1,y2=np.clip([y1,y2],0,h)
        crop=image[y1:y2,x1:x2]
    if min(x2-x1,y2-y1)<16:
        return None
    # Preserve geometry at reduced resolution; this evidence never returns
    # masks or boxes to the mapper. No frame/image is written to disk.
    if region is None and max(crop.shape[:2])>384:
        import cv2
        scale=384/max(crop.shape[:2])
        crop=cv2.resize(crop,None,fx=scale,fy=scale)
    config=detector.config
    prompts=tuple(f'{color} {detection.class_name}' for color in colors)
    try:
        detector.config=replace(config,class_prompts=prompts)
        results=detector.detect(crop)
    finally:
        detector.config=config
    floor=float(getattr(config,'confidence',.12))
    scores={color:floor for color in colors}
    detected=set()
    ch,cw=crop.shape[:2]
    expected = region.object_box if region is not None else np.array([0.,0.,cw,ch])
    lo,top,hi,bottom=expected
    area=(hi-lo)*(bottom-top)
    for item in results:
        parts=item.class_name.split(' ',1)
        if len(parts)!=2 or parts[0] not in scores or parts[1]!=detection.class_name:
            continue
        a,b,c,d=np.asarray(item.box,float)
        if not np.isfinite([a,b,c,d,item.confidence]).all():
            continue
        intersection=max(0.,min(hi,c)-max(lo,a))*max(0.,min(bottom,d)-max(top,b))
        union=area+max(0.,c-a)*max(0.,d-b)-intersection
        if union<=0 or intersection/union<.35:
            continue
        color=parts[0]
        scores[color]=max(scores[color],float(np.clip(item.confidence,0.,1.)))
        detected.add(color)
    result = dict(source='sam3_contrastive_roi',queried_colors=colors,scores=scores,
                detected_colors=sorted(detected),crop_box=[int(x1),int(y1),int(x2),int(y2)])
    if region is not None:
        result['alignment'] = dict(attribute='color', concepts=list(prompts), values=colors,
            sam3_scores=[scores[c] if c in detected else 0. for c in colors], region=region.metadata())
    return result
