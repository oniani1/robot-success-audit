"""Read-only renders for fit seed 0, start 9017/0 with unmodified stock stepping."""
import csv
import metaworld
import mujoco as mj
import numpy as np
from PIL import Image
from model import ROOT, load_policy

bench=metaworld.MT1("basketball-v3",seed=9017)
env=bench.train_classes["basketball-v3"]()
env.set_task(bench.train_tasks[0])
rows=[]
with mj.Renderer(env.model,height=348,width=440) as renderer:
    for mode in ('center','script'):
        predict=load_policy(mode,0)
        o,_=env.reset(seed=9017)
        mid=env.data.body('hooplink').xpos.copy()-[0,0,.001]
        cam=mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.lookat[:]=mid+[0,0,.028]
        cam.distance,cam.elevation,cam.azimuth=.39,-10,32
        opt=mj.MjvOption()
        opt.sitegroup[:]=0
        frames={}
        prev=o[6]
        for t in range(1,501):
            o,r,_,_,info=env.step(predict(o,t-1))
            if mode=='center' and prev>mid[2]>=o[6]:
                crossing=t
            prev=o[6]
            if 100<=t<=240:
                renderer.update_scene(env.data,cam,scene_option=opt)
                frames[t]=renderer.render()
            rows.append((mode,t,*o[4:7]-mid,r,int(info['success'])))
        print(mode,crossing,rows[-1],flush=True)
        for k,t in enumerate([crossing-5,crossing,crossing+3]):
            Image.fromarray(frames[t]).save(ROOT/f'{mode}{k}.png')
env.close()
with (ROOT/'figure.csv').open('w',newline='') as out:
    w=csv.writer(out)
    w.writerow(['mode','step','rel_x','rel_y','rel_z','reward','success'])
    w.writerows(rows)
