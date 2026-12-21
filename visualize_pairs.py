"""Write RGB/thermal/overlay panels for coordinate and registration inspection."""
import argparse
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from data import Pairs

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--manifest',required=True)
    p.add_argument('--output',default='pair_checks');p.add_argument('--count',type=int,default=8)
    p.add_argument('--unlabeled',action='store_true');p.add_argument('--geometry-mode',choices=['registered','native_resize'],default='native_resize');a=p.parse_args()
    dataset=Pairs(a.root,a.manifest,not a.unlabeled,geometry_mode=a.geometry_mode)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    for i in range(min(len(dataset),a.count)):
        r,t,y,key=dataset[i]
        images=[Image.fromarray((x.permute(1,2,0).numpy()*255).astype('uint8')) for x in (r,t)]
        images.append(Image.blend(images[0],images[1],.5))
        w,h=images[0].size;canvas=Image.new('RGB',(3*w,h+30))
        for j,(im,label) in enumerate(zip(images,('RGB','Thermal','50% overlay'))):
            if y is not None:
                d=ImageDraw.Draw(im)
                for b in y['boxes'].tolist():d.rectangle(b,outline='lime',width=3)
            canvas.paste(im,(j*w,30));ImageDraw.Draw(canvas).text((j*w+8,8),label,fill='white')
        canvas.save(out/f'pair_{i:04d}.jpg')
    print(out.resolve())
if __name__=='__main__':main()
