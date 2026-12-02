"""Partial real attributes guide safe observation, never target acceptance."""
from dataclasses import replace

from .search_color_fusion import pixel_contradiction
from .search_vehicle_types import target_key,without_vehicle_type


def observation_hints(detector, image, detections, masks):
    from .search_perception import observed_color_scores,overlap
    from .target_search import matches_clue
    request=detector.request
    if request.instance_id or request.near_instance_id:return []
    category=replace(without_vehicle_type(request),color=None)
    result=[]
    for detection,mask in zip(detections,masks):
        if detection.class_name not in {'car','truck','van','bus'}:continue
        if not matches_clue({'class_name':detection.class_name},category):continue
        if detection.confidence<request.min_confidence:continue
        fields=detector.vehicle_type_fields(detection)
        style=getattr(request,'vehicle_type',None)
        type_evidence=fields.get('vehicle_type_evidence',{})
        if style and (type_evidence.get('latest_winner') not in (None,style) or
                fields.get('vehicle_type_status')=='confirmed' and fields.get('vehicle_type')!=style):continue
        pixels=observed_color_scores(image,mask,detection.box)
        share=pixels.get(request.color,0.) if request.color else 1.
        if request.color and pixel_contradiction(pixels,request.color):continue
        text=max((d.confidence for d in detector.text_candidates if overlap(d.box,detection.box)>=.5),default=0.)
        color_text=max((e['scores'].get(request.color,0.) for d,e in detector.semantic_candidates
                        if overlap(d.box,detection.box)>=.5),default=0.)
        strong_color=bool(request.color and share>=.6)
        supported=(max(text,color_text)>=max(.25,request.min_confidence)
                   or bool(style and type_evidence.get('candidate')==style))
        if request.color and not (strong_color or share>=.12 and supported):continue
        if not request.color and not supported:continue
        actual_color=max(pixels,key=pixels.get) if pixels else None
        if (matches_clue(dict(class_name=detection.class_name,color=actual_color,**fields),request)
                and (not request.color or share>=.6)):continue
        hint=dict(query=list(target_key(request)),strength=.55 if strong_color else .35,
            purpose='safe_observation_only',basis='real_class_partial_attributes',requested_color_share=share,
            target_text_score=float(text),color_comparison_score=float(color_text))
        result.append((detection,mask,hint))
    return result
