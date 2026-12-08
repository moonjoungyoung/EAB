"""Local Korean mission OCR and language-independent party/roster controls.

OCR is deliberately restricted to the three mission lines. A missing or unknown
condition is never interpreted as unrestricted party composition.
"""
from __future__ import annotations

from pathlib import Path
import re

import cv2
import numpy as np

from .image_matcher import ImageMatcher, read_image


class EpisodeParty:
    ELEMENTS = {'화염':'fire','냉기':'ice','자연':'forest','광':'light','암':'dark'}
    NON_ELEMENT = frozenset({'지역최초클리어','이어하기없이클리어',
                            '전투불능영웅없이클리어','전투불능없이클리어',
                            '스테이지클리어'})
    HUES = {'fire':(0,18),'ice':(88,115),'forest':(35,85),
            'light':(18,35),'dark':(125,170)}
    FILTER_X = {'fire':524,'ice':591,'forest':658,'light':726,'dark':792}

    def __init__(self, root, ocr=None):
        self.root = Path(root)
        self.ocr = ocr
        self._condition_cache = None
        self._verified_filter = None
        self.last_error = None
        self._controls = {}
        for name in ('remove','swap','plus','filter_panel','filter_arrow'):
            image = read_image(self.root / 'images/episode' / f'{name}.png')
            if image is None:
                raise RuntimeError(f'에피소드 편성 이미지 누락: {name}')
            self._controls[name] = image
        self._elements = {}
        for element in self.HUES:
            path = self.root / 'images/episode' / f'{element}.png'
            if not path.is_file():
                path = self.root / 'images/chaos/hero_selection/templates/controls' / f'{element}_1.png'
            image = read_image(path)
            if image is None:
                raise RuntimeError(f'속성 이미지 누락: {element}')
            hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
            low,high=self.HUES[element]
            mask=((hsv[:,:,0]>=low)&(hsv[:,:,0]<=high)&
                  (hsv[:,:,1]>100)&(hsv[:,:,2]>70)).astype(np.uint8)*255
            if np.count_nonzero(mask)<15:
                raise RuntimeError(f'속성 이미지 마스크 확인 실패: {element}')
            self._elements[element]=np.dstack((image,mask))

    def _ocr_line(self, sample):
        if self.ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            self.ocr=RapidOCR(rec_model_path=str(self.root/'assets/ocr/korean_PP-OCRv4_rec_mobile.onnx'),
                             intra_op_num_threads=2,inter_op_num_threads=2)
        rows,_=self.ocr(cv2.resize(sample,None,fx=3,fy=3),use_det=False,use_cls=False)
        if not rows or len(rows)!=1:
            return None
        text,confidence=rows[0]
        if confidence<.90:
            return None
        return re.sub(r'[\s.,·]','',text)

    def condition(self, frame, offset=(0, 0)):
        self.last_error=None
        if frame is None or frame.shape!=(720,1280,3):
            self.last_error='condition_unknown'
            return None
        dx, dy = offset
        samples=[frame[y+dy:y+dy+29,963+dx:1258+dx] for y in (175,203,231)]
        # Exact crop caching avoids repeatedly running the model on static UI.
        key=tuple(sample.tobytes() for sample in samples)
        if self._condition_cache is not None and self._condition_cache[0]==key:
            result=self._condition_cache[1]
            self.last_error='condition_unknown' if result is None else None
            return result
        lines=[self._ocr_line(sample) for sample in samples]
        result=self.parse_conditions(lines)
        self._condition_cache=(key,result)
        self.last_error='condition_unknown' if result is None else None
        return result

    @classmethod
    def parse_conditions(cls, lines):
        if len(lines)!=3 or any(not line for line in lines):
            return None
        required=set()
        for line in lines:
            if line in cls.NON_ELEMENT:
                continue
            match=re.fullmatch(r'(화염|냉기|자연|광|암)속성영웅1명(?:이상)?파티편성',line)
            if not match:
                return None
            required.add(cls.ELEMENTS[match.group(1)])
        if len(required)>1:
            return None
        return next(iter(required)) if required else 'any'

    def _control(self, frame, name, x, y):
        template=self._controls[name]
        h,w=template.shape[:2]
        roi=frame[max(0,y-9):y+h+9,max(0,x-9):x+w+9]
        scores=cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED)
        _,score,_,(dx,dy)=cv2.minMaxLoc(scores)
        found=roi[dy:dy+h,dx:dx+w]
        return score>=.86 and np.abs(found.astype(float)-template).mean()<28

    def reset_stage(self):
        """Require filter verification for each newly opened stage."""
        self._verified_filter=None
        self.last_error=None

    def filter_open(self, frame):
        return (frame is not None and frame.shape==(720,1280,3) and
                self._control(frame,'filter_panel',350,135) and
                self._control(frame,'filter_arrow',1152,408))

    @staticmethod
    def _filter_active(frame,x):
        # Left padding of each button excludes its icon and label.
        crop=frame[187:207,x-23:x-16]
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        return np.mean((hsv[:,:,1]<65)&(hsv[:,:,2]>175))>.75

    def _filter_state(self,frame,element):
        active={name for name,x in self.FILTER_X.items() if self._filter_active(frame,x)}
        if element not in active:
            return ('roster_filter_choose',(element,self.FILTER_X[element],197))
        other=[name for name in self.FILTER_X if name in active and name!=element]
        if other:
            return ('roster_filter_trim',(element,self.FILTER_X[other[0]],197))
        self._verified_filter=element
        return ('roster_filter_close',(element,1057,92))

    def bottom_matches(self, frame, element):
        if frame is None or frame.shape!=(720,1280,3):
            return False
        if self._control(frame,'remove',372,415) or self._control(frame,'swap',410,406):
            return False
        if element=='any':
            return True
        if element not in self.HUES:
            return False
        # Level badge fill encodes element; white digits are excluded by S.
        hsv=cv2.cvtColor(frame[260:320,403:450],cv2.COLOR_BGR2HSV)
        counts={name:int(np.count_nonzero((hsv[:,:,0]>=low)&(hsv[:,:,0]<=high)&
                    (hsv[:,:,1]>100)&(hsv[:,:,2]>130)))
                for name,(low,high) in self.HUES.items()}
        ordered=sorted(counts.items(),key=lambda item:item[1],reverse=True)
        return ordered[0][0]==element and ordered[0][1]>=180 and ordered[0][1]>ordered[1][1]*1.8

    def _element_matches(self, frame, element, region):
        x,y,w,h=region
        sample=frame[y:y+h,x:x+w]
        matches=[]
        for scale in (.8,.9,1.0):
            template=cv2.resize(self._elements[element],None,fx=scale,fy=scale)
            template[:,:,3]=np.where(template[:,:,3]>127,255,0)
            scores=ImageMatcher.match_template(sample,template)
            # Inspect bounded local maxima rather than returning arbitrary
            # pixels when no eligible symbol was actually found.
            for _ in range(12):
                _,score,_,(mx,my)=cv2.minMaxLoc(scores)
                if score<.80:
                    break
                th,tw=template.shape[:2]
                matches.append((x+mx+tw//2,y+my+th//2,score))
                scores[max(0,my-15):my+16,max(0,mx-15):mx+16]=-1
        return sorted(matches,key=lambda item:(item[1],-item[2]))

    def roster(self, frame, element):
        self.last_error=None
        if element not in self._elements or frame is None or frame.shape!=(720,1280,3):
            return None
        if self.filter_open(frame):
            return self._filter_state(frame,element)
        removed=self._control(frame,'remove',372,415)
        placing=self._control(frame,'swap',410,406)
        if not removed and not placing:
            return None
        if self._verified_filter!=element:
            return ('roster_filter',(element,1057,92))
        selected=self._element_matches(frame,element,(1045,278,40,40))
        if selected and self._control(frame,'plus',939,263):
            if placing:
                return ('roster_place',(element,437,431))
            return ('roster_apply',(element,954,279))
        if placing:
            return None
        candidates=self._element_matches(frame,element,(1035,150,105,460))
        if not candidates:
            self.last_error='roster_candidate_missing'
            return None
        _,y,_=candidates[0]
        return ('roster',(element,1165,int(y-14)))
