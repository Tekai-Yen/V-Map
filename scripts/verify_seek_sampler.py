"""Independent sequential decoding reference for a fixed short Video-MME source."""
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from common import ROOT, atomic_json, stable_hash


def verify():
    cfg=json.loads((ROOT/'configs/external_validation.json').read_text())
    row=next(r for r in cfg['rows'] if r['duration_group']=='short')
    key=stable_hash(f"{row['video_id']}:32:100352:12544")[:24]
    with np.load(Path('/tmp/tekai324_deer/frames')/(key+'.npz')) as cache:
        actual=cache['frames'];times=cache['timestamps']
    with av.open(row['video_path']) as container:
        stream=container.streams.video[0]
        stream.codec_context.thread_count=2
        rate=float(stream.average_rate or 25)
        start=float((stream.start_time or 0)*stream.time_base)
        duration=float(stream.duration*stream.time_base) if stream.duration else container.duration/av.time_base
        requested=np.linspace(start,start+max(0,duration-1/rate),32)
        index=0
        reference_times=[]
        max_pixel_error=0
        for frame in container.decode(stream):
            t=float(frame.time)
            if index<32 and t>=requested[index]-.5/rate:
                image=frame.to_image()
                h,w=smart_resize(image.height,image.width,factor=28,min_pixels=12544,max_pixels=100352)
                image=np.asarray(image.resize((w,h),Image.Resampling.BICUBIC))
                max_pixel_error=max(max_pixel_error,int(np.abs(image.astype(int)-actual[index].astype(int)).max()))
                reference_times.append(t)
                index+=1
            if index==32:
                break
    assert index==32
    max_time_error=float(np.max(np.abs(np.array(reference_times)-times)))
    assert max_time_error < 1e-6 and max_pixel_error == 0
    report={'passed':True,'id':row['id'],'frames':32,'max_timestamp_error_seconds':max_time_error,
            'max_uint8_pixel_difference':max_pixel_error,'reference':'Independent sequential decode with same declared uniform timestamp rule and resize',
            'scope':'One prespecified first short source; all-source cache shape/timestamp checks are separate.'}
    atomic_json(ROOT/'results/external/seek_sampler_verification.json',report)
    return report


if __name__=='__main__':
    print(json.dumps(verify()))
